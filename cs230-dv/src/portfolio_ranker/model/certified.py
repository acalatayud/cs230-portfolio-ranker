"""Certified goal-conditioned ranker (ours): the network and one week of decisions for a family.

Investors with the same exclusions (a family) hold w_i = x_i * p: one learned stock mix p, scaled by exposures
x_i that are monotone in caution. Guarantees on executed portfolios, for any market path (proof sketch in the
README):
  C1  if a is more cautious than b: w_a <= w_b for every stock and w_a'Sw_a <= w_b'Sw_b for any S;
  C2  weekly loss-limit breach rate <= alpha + (log(1/L) + eta) / (eta T)   (controller.py).
"""
from __future__ import annotations

import torch
from torch import nn

from ..config import MAX_W
from .layers import EPS, cap_renorm, zero_init

REF_GAMMA_INDEX = 1                     # base mix from the gamma = 9 base portfolio
_SP1 = 0.5413                           # softplus(0.5413) = 1


F_BOUND = 1.5                           # market adjustment of exposure limited to exp(+-1.5)


class CertifiedPolicy(nn.Module):
    """mix_arch "linear": stock scores = log(base mix) + linear(features) (generalizes best on noisy
    returns); "attention": per-stock MLP + self-attention across stocks."""

    def __init__(self, n_stock_features: int, n_market: int, d: int = 32, heads: int = 4, dropout: float = 0.2,
                 band_mix: float = 0.01, band_exposure: float = 0.02, mix_arch: str = "linear"):
        super().__init__()
        self.init_kwargs = dict(n_stock_features=n_stock_features, n_market=n_market, d=d, heads=heads,
                                dropout=dropout, band_mix=band_mix, band_exposure=band_exposure, mix_arch=mix_arch)
        self.mix_arch = mix_arch
        if mix_arch == "linear":
            self.lin = zero_init(nn.Linear(n_stock_features, 1))
        else:
            self.enc = nn.Linear(n_stock_features + 1, d)
            self.drop = nn.Dropout(dropout)
            self.norm = nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.ReLU(), zero_init(nn.Linear(d, 1)))
        self.expo = nn.Sequential(nn.Linear(n_market + 2, d), nn.ReLU(), zero_init(nn.Linear(d, 3)))
        self.band = nn.Sequential(nn.Linear(n_market + 2, d), nn.ReLU(), zero_init(nn.Linear(d, 2)))
        self.band_scale = (band_mix, band_exposure)

    def mix(self, z, x_mix, allowed, cap):
        """Target stock mix (B,N): sums to 1, weights <= cap."""
        lx = torch.log(x_mix + EPS)
        if self.mix_arch == "linear":
            s = lx + self.lin(z).squeeze(-1)
        else:
            e = self.drop(torch.relu(self.enc(torch.cat([z, lx[..., None] / 10], -1))))
            q = self.norm(e)
            att, _ = self.attn(q, q, q, key_padding_mask=~allowed, need_weights=False)
            s = lx + self.head(e + att).squeeze(-1)
        return cap_renorm(torch.softmax(s.masked_fill(~allowed, float("-inf")), -1), cap)

    def _market(self, m, rho, miss):
        miss = torch.zeros_like(rho) if miss is None else miss
        return torch.cat([m, torch.log(rho)[:, None], miss[:, None]], -1)

    def exposure(self, m, rho, gamma, kappa, miss=None):
        """Target exposure (B,G), non-increasing in gamma and kappa."""
        f, c, k = self.expo(self._market(m, rho, miss)).unbind(-1)
        f = F_BOUND * torch.tanh(f / F_BOUND)
        a = nn.functional.softplus(c + _SP1)                 # > 0, starts at 1 (Merton)
        s = 0.5 * nn.functional.softplus(k + _SP1)
        e = rho[:, None] * gamma ** (-a[:, None]) * torch.exp(f[:, None] - s[:, None] * kappa * 5)
        return torch.clamp(e, max=1.0)

    def bands(self, m, rho, miss=None):
        out = nn.functional.softplus(self.band(self._market(m, rho, miss)) + _SP1)
        return self.band_scale[0] * out[:, 0], self.band_scale[1] * out[:, 1]


def family_step(model: CertifiedPolicy, z, m, x_mix, allowed, cov, mu_excess, p_prev, x_prev, gamma, kappa,
                use_band: bool = True, cap: float = MAX_W, miss=None, miss_input: bool = True,
                miss_rule: float = 0.0):
    """One week for B families of G investors; returns executed mix, exposures, target mix, target exposure.
    cov: (B, N, N) covariance, or a function returning the (B,) variance of a (B, N) mix (factor form).
    miss (B,): risk-miss signal, log(realized / predicted variance) of the base mix over past weeks; it is a
    network input if miss_input, and scales every exposure by exp(-miss_rule * miss) (same factor for the
    whole family, so the order of exposures is kept)."""
    p_t = model.mix(z, x_mix, allowed, cap)
    var = (cov(p_t) if callable(cov) else torch.einsum("bn,bnm,bm->b", p_t, cov, p_t)).clamp(min=1e-10)
    rho = (mu_excess / var).clamp(min=1e-3, max=1e3)
    m_in = miss if miss_input else None
    e = model.exposure(m, rho, gamma, kappa, m_in)
    if miss is not None and miss_rule:
        e = torch.clamp(e * torch.exp(-miss_rule * miss)[:, None], max=1.0)
    if not use_band:
        return p_t, e, p_t, e
    b_mix, b_exp = model.bands(m, rho, m_in)
    has_prev = (p_prev.sum(1, keepdim=True) > 0).to(p_t.dtype)
    q = torch.minimum(torch.maximum(p_prev * allowed, p_t - b_mix[:, None]), p_t + b_mix[:, None])
    q = torch.where(allowed, q, torch.zeros_like(q))
    p = has_prev * cap_renorm(q, cap) + (1 - has_prev) * p_t
    x = torch.minimum(torch.maximum(x_prev, e - b_exp[:, None]), e + b_exp[:, None]).clamp(0.0, 1.0)
    return p, x, p_t, e


def drift(p, x, r, rf):
    """Shared mix and exposures after a week of returns."""
    growth = torch.prod(1 + r, dim=1)                                   # (B,N)
    vp = (p * growth).sum(1, keepdim=True)                              # mix growth (B,1)
    cash = torch.prod(1 + rf, dim=1)[:, None]                           # (B,1)
    p_new = p * growth / vp.clamp(min=1e-12)
    x_new = x * vp / (x * vp + (1 - x) * cash)
    return p_new, x_new


def target_base_mix(base_ref: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """Base portfolio rescaled to a 100% invested mix over the allowed stocks (uniform if it holds none)."""
    x = base_ref * allowed
    s = x.sum(1, keepdim=True)
    uniform = allowed.to(x.dtype) / allowed.sum(1, keepdim=True).clamp(min=1)
    return torch.where(s > 1e-8, x / s.clamp(min=1e-12), uniform)
