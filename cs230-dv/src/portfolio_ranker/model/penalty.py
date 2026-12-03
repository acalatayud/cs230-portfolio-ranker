"""Goal-conditioned ranker (consistency by penalty): target t = capped softmax of
log(base) + f(stock features, holdings | goal), then a learned no-trade band around t.
Untrained, t equals the base portfolio."""
from __future__ import annotations

import torch
from torch import nn

from .layers import EPS, capped_softmax, zero_init

GOAL_DIM = 5


class GoalRanker(nn.Module):
    """Goal-modulated (FiLM) stock encoder, attention across stocks, capped softmax with cash, no-trade gate."""

    def __init__(self, n_stock_features: int, n_market: int, d: int = 64, heads: int = 4, band: float = 0.01,
                 dropout: float = 0.0):
        super().__init__()
        self.init_kwargs = dict(n_stock_features=n_stock_features, n_market=n_market, d=d, heads=heads, band=band,
                                dropout=dropout)
        self.enc = nn.Linear(n_stock_features + 2, d)
        self.drop = nn.Dropout(dropout)
        self.film = zero_init(nn.Linear(GOAL_DIM, 2 * d))
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.ReLU(), zero_init(nn.Linear(d, 1)))
        self.cash = nn.Sequential(nn.Linear(n_market + GOAL_DIM + 1 + d, d), nn.ReLU(), zero_init(nn.Linear(d, 1)))
        self.band_scale = band
        self.gate = nn.Sequential(nn.Linear(n_market + GOAL_DIM + 2, d), nn.ReLU(),
                                  zero_init(nn.Linear(d, 1), 0.5413))        # softplus(0.5413) = 1

    def forward(self, z, m, x, h, g, allowed, cap: float, use_gate: bool = True, max_turnover: float | None = None):
        """z (B,N,F) stock features, m (B,M) market features, x (B,N) base weights, h (B,N) holdings,
        g (B,GOAL_DIM) goal vector, allowed (B,N) bool (valid and not excluded).
        Returns (w, target, band): w (B,N) stock weights after trading (cash = 1 - sum)."""
        lx = torch.log(x + EPS)
        e = self.drop(torch.relu(self.enc(torch.cat([z, lx[..., None] / 10, 10 * h[..., None]], -1))))
        a, b = self.film(g).chunk(2, dim=-1)
        e = e * (1 + a[:, None]) + b[:, None]
        q = self.norm(e)
        att, _ = self.attn(q, q, q, key_padding_mask=~allowed, need_weights=False)
        e = e + att
        s = (lx + self.head(e).squeeze(-1)).masked_fill(~allowed, float("-inf"))
        mask = allowed[..., None].to(e.dtype)
        pooled = (e * mask).sum(1) / mask.sum(1).clamp(min=1)
        xc = (1 - x.sum(1)).clamp(min=0)
        sc = torch.log(xc + EPS) + self.cash(torch.cat([m, g, xc[:, None], pooled], -1)).squeeze(-1)
        target = capped_softmax(torch.cat([s, sc[:, None]], -1), cap)[:, :-1]

        hs = h * allowed
        if use_gate:
            gin = torch.cat([m, g, (target - hs).abs().sum(1, keepdim=True), 1 - hs.sum(1, keepdim=True)], -1)
            band = self.band_scale * nn.functional.softplus(self.gate(gin))
            lo = torch.where(allowed, target - band, torch.zeros_like(target))
            hi = torch.where(allowed, target + band, torch.zeros_like(target))
            w = torch.minimum(torch.maximum(hs, lo), hi)
            w = w / torch.clamp(w.sum(1, keepdim=True), min=1.0)
        else:
            band = torch.zeros_like(xc[:, None])
            w = target
        step = w - hs
        if max_turnover is not None:
            step = step * torch.clamp(max_turnover / (step.abs().sum(1, keepdim=True) + 1e-12), max=1.0)
        w = torch.clamp(hs + step, min=0.0, max=cap)
        return w, target, band

