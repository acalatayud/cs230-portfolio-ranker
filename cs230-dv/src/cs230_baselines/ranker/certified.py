"""Certified goal-conditioned ranker. Investors with the same exclusions (a family) hold
w_i = x_i * p: one learned stock mix p, scaled by exposures x_i that are monotone in caution.
Guarantees on executed portfolios, for any market path (proof sketch in the README):
  C1  if a is more cautious than b: w_a <= w_b for every stock and w_a'Sw_a <= w_b'Sw_b for any S;
  C2  weekly loss-limit breach rate <= alpha + (log(1/L) + eta) / (eta T).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..config import COST, HORIZON, MAX_W
from ..covariance import full_covariance
from ..goals import GOALS, LOSS_AVERSION, Goal, is_excluded, more_cautious
from .base import BaseQP
from .data import (
    MARKET_COLS,
    STOCK_COLS,
    TRAIN_GAMMAS,
    WeekData,
    base_mix,
    drift_holdings,
    excluded_mask,
    risk_miss_value,
    stock_inputs,
)
from .model import EPS, _zero, week_utility

log = logging.getLogger(__name__)
REF_GAMMA_INDEX = 1                     # base mix from the gamma = 9 base portfolio
_SP1 = 0.5413                           # softplus(0.5413) = 1


def cap_renorm(q: torch.Tensor, cap: float, iters: int = 20) -> torch.Tensor:
    """Scale non-negative weights to sum 1 with every weight <= cap (water-filling)."""
    q = torch.relu(q)
    q = q / q.sum(-1, keepdim=True).clamp(min=1e-12)
    for _ in range(iters):
        excess = torch.relu(q - cap).sum(-1, keepdim=True)
        if float(excess.detach().max()) < 1e-9:
            break
        q = torch.clamp(q, max=cap)
        free = (q < cap - 1e-9).to(q.dtype) * q
        q = q + excess * free / free.sum(-1, keepdim=True).clamp(min=1e-12)
    return q


F_BOUND = 1.5                           # market adjustment of exposure limited to exp(+-1.5)


class CertifiedPolicy(nn.Module):
    """mix_arch "linear": stock scores = log(base mix) + linear(features) (generalizes best on noisy
    returns); "attention": per-stock MLP + self-attention across stocks."""

    def __init__(self, n_stock_features: int, n_market: int, d: int = 32, heads: int = 4, dropout: float = 0.2,
                 band_mix: float = 0.01, band_exposure: float = 0.02, mix_arch: str = "linear"):
        super().__init__()
        self.mix_arch = mix_arch
        if mix_arch == "linear":
            self.lin = _zero(nn.Linear(n_stock_features, 1))
        else:
            self.enc = nn.Linear(n_stock_features + 1, d)
            self.drop = nn.Dropout(dropout)
            self.norm = nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.ReLU(), _zero(nn.Linear(d, 1)))
        self.expo = nn.Sequential(nn.Linear(n_market + 2, d), nn.ReLU(), _zero(nn.Linear(d, 3)))
        self.band = nn.Sequential(nn.Linear(n_market + 2, d), nn.ReLU(), _zero(nn.Linear(d, 2)))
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


@dataclass
class CertifiedConfig:
    rollout_weeks: int = 13
    batch_starts: int = 32
    steps_per_epoch: int = 50
    max_epochs: int = 40
    patience: int = 6
    lr: float = 3e-4
    policy_lr_mult: float = 3.0
    weight_decay: float = 1e-4
    hidden: int = 32
    dropout: float = 0.2
    deviation_weight: float = 0.5
    use_band: bool = True
    p_exclusion: float = 0.25
    p_loss_averse: float = 0.25
    p_start_invested: float = 0.5
    controller_eta: float = 1.0
    use_controller: bool = True
    mix_arch: str = "linear"
    use_miss: bool = True                   # risk-miss signal as an input to exposure and bands
    miss_rule: float = 0.0                  # fixed exposure scaling (realized / predicted variance)^-miss_rule
    cost_aware_mix: bool = True             # shared mix from the cost-aware Markowitz path (else cost-free)
    keep_last: bool = False                 # keep the final epoch (no early stopping), for fixed-length training


def _tensors(d: WeekData) -> dict[str, torch.Tensor]:
    t = {k: torch.from_numpy(np.ascontiguousarray(getattr(d, k))) for k in ["z", "m", "cov", "r", "rf", "base"]}
    t["valid"] = torch.from_numpy(d.valid)
    t["esg"] = torch.from_numpy(excluded_mask(next(g for g in GOALS if g.excluded), d.tickers))
    t["mu_excess"] = torch.from_numpy(d.mu_excess.astype(np.float32))
    t["miss"] = torch.from_numpy(np.asarray(d.miss, dtype=np.float32))
    t["base_ca"] = torch.from_numpy(np.ascontiguousarray(d.base_ca))
    return t


def _base_mix(base_ref, allowed):
    x = base_ref * allowed
    s = x.sum(1, keepdim=True)
    uniform = allowed.to(x.dtype) / allowed.sum(1, keepdim=True).clamp(min=1)
    return torch.where(s > 1e-8, x / s.clamp(min=1e-12), uniform)


def family_rollout(model, T, starts, K, excl, kappa, invested, cfg: CertifiedConfig):
    """Returns utility (K, B*G) and target-to-base mix distance (K, B)."""
    B, G = len(starts), len(TRAIN_GAMMAS)
    gam = torch.tensor(TRAIN_GAMMAS, dtype=torch.float32).expand(B, G)
    kap = kappa[:, None].expand(B, G)
    allowed0 = T["valid"][starts] & ~(excl[:, None] & T["esg"][None])
    inv = invested[:, None]
    ref = (lambda t: T["base_ca"][t]) if cfg.cost_aware_mix else (lambda t: T["base"][t, REF_GAMMA_INDEX])
    p = _base_mix(ref(starts), allowed0) * inv
    x = T["base"][starts].sum(-1) * inv
    U_all, dev_all = [], []
    for k in range(K):
        t = starts + k
        allowed = T["valid"][t] & ~(excl[:, None] & T["esg"][None])
        x_mix = _base_mix(ref(t), allowed)
        p_new, x_new, p_t, _ = family_step(model, T["z"][t], T["m"][t], x_mix, allowed, T["cov"][t],
                                           T["mu_excess"][t], p, x, gam, kap, cfg.use_band, miss=T["miss"][t],
                                           miss_input=cfg.use_miss, miss_rule=cfg.miss_rule)
        h = (x[:, :, None] * p[:, None, :]).reshape(B * G, -1)
        w = (x_new[:, :, None] * p_new[:, None, :]).reshape(B * G, -1)
        r = T["r"][t].repeat_interleave(G, 0)
        rf = T["rf"][t].repeat_interleave(G, 0)
        U, _, _, _ = week_utility(w, h, r, rf, gam.reshape(-1), kap.reshape(-1), COST)
        U_all.append(U)
        dev_all.append((p_t - x_mix).abs().sum(1))
        p, x = drift(p_new, x_new, T["r"][t], T["rf"][t])
    return torch.stack(U_all), torch.stack(dev_all)


def _loss(U, dev, cfg):
    return -52 * U.mean() + cfg.deviation_weight * dev.mean()


@torch.no_grad()
def evaluate_dev(model, T, cfg) -> dict:
    W = T["z"].shape[0]
    configs = [(False, 0.0), (True, 0.0), (False, LOSS_AVERSION)]
    U, dev = family_rollout(model.eval(), T, torch.zeros(len(configs), dtype=torch.long), W,
                            torch.tensor([c[0] for c in configs]),
                            torch.tensor([c[1] for c in configs], dtype=torch.float32),
                            torch.zeros(len(configs)), cfg)
    ce = (52 * U.mean(0)).view(len(configs), -1)[0]
    return {"loss": float(_loss(U, dev, cfg)), "deviation": float(dev.mean()),
            **{f"dev_CE_gamma{int(g)}": float(c) for g, c in zip(TRAIN_GAMMAS, ce, strict=True)}}


def train_certified(train: WeekData, dev: WeekData, cfg: CertifiedConfig, seed: int):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    T, D = _tensors(train), _tensors(dev)
    model = CertifiedPolicy(len(STOCK_COLS) + 1, T["m"].shape[1], d=cfg.hidden, dropout=cfg.dropout,
                            mix_arch=cfg.mix_arch)
    policy = [p for n, p in model.named_parameters() if n.split(".")[0] in ("expo", "band")]
    rest = [p for n, p in model.named_parameters() if n.split(".")[0] not in ("expo", "band")]
    opt = torch.optim.Adam([{"params": rest}, {"params": policy, "lr": cfg.lr * cfg.policy_lr_mult}],
                           lr=cfg.lr, weight_decay=cfg.weight_decay)
    start = evaluate_dev(model, D, cfg)
    best, bad, history = start["loss"], 0, [{"epoch": 0, **start}]
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    W = T["z"].shape[0]
    epoch = 0
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        losses = []
        for _ in range(cfg.steps_per_epoch):
            B = cfg.batch_starts
            starts = torch.from_numpy(rng.integers(0, W - cfg.rollout_weeks + 1, B))
            excl = torch.from_numpy(rng.random(B) < cfg.p_exclusion)
            kappa = torch.from_numpy(np.where(rng.random(B) < cfg.p_loss_averse, LOSS_AVERSION, 0.0).astype(np.float32))
            invested = torch.from_numpy((rng.random(B) < cfg.p_start_invested).astype(np.float32))
            U, dev = family_rollout(model, T, starts, cfg.rollout_weeks, excl, kappa, invested, cfg)
            loss = _loss(U, dev, cfg)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        ev = evaluate_dev(model, D, cfg)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), **ev})
        if ev["loss"] < best - 1e-4:
            best, bad = ev["loss"], 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience and not cfg.keep_last:
                break
    if not cfg.keep_last:
        model.load_state_dict(best_state)
    log.info("[certified] seed %d: %d epochs, best dev loss %.4f (untrained %.4f)", seed, epoch, best, start["loss"])
    return model.eval(), history


class LossLimitController:
    """Order-preserving adaptive-conformal exposure caps (C2, keeps C1)."""

    def __init__(self, goals: list[Goal], eta: float):
        self.eta = eta
        self.order = sorted(goals, key=lambda g: (g.risk_aversion, g.loss_aversion, -g.weekly_loss_limit,
                                                  -g.breach_rate, g.name))
        self.theta = {g.name: 0.0 for g in goals}

    def caps(self) -> dict[str, float]:
        m = {}
        for i, g in enumerate(self.order):
            looser = [m[b.name] for b in self.order[:i] if more_cautious(g, b)]
            m[g.name] = min([float(np.exp(self.theta[g.name]))] + looser)
        return m

    def update(self, goal: Goal, weekly_return: float) -> None:
        breach = float(weekly_return < -goal.weekly_loss_limit)
        self.theta[goal.name] = min(0.0, self.theta[goal.name] + self.eta * (goal.breach_rate - breach))


class _Family:
    def __init__(self, goals, eta):
        self.goals = goals
        self.controller = LossLimitController(goals, eta)
        self.last = None                                    # (date, mix, exposures, cash return)
        self.cache: dict = {}


class CertifiedRankerStrategy:
    """Decides for a whole family once per week; each goal reads its own x_i * p."""
    goal_aware = True

    def __init__(self, name: str, models: list[CertifiedPolicy], tickers: list[str], mu_market: float,
                 cfg: CertifiedConfig, qp, cov_cache: dict, goals: list[Goal], miss_history=None,
                 ca_start: np.ndarray | None = None):
        """miss_history: (pv, rv) of the base mix for the weeks before the evaluation split;
        ca_start: holdings of the cost-aware base path at the start of the evaluation split."""
        self.name, self.models, self.tickers, self.mu_market, self.cfg = name, models, tickers, mu_market, cfg
        self.qp, self.cov_cache, self.goals = qp, cov_cache, goals
        self.families: dict = {}
        pv, rv = miss_history if miss_history is not None else ([], [])
        self.pv, self.rv = list(pv), list(rv)
        self.last_mix = None                                # (date, base mix) for the realized variance
        self.miss_cache: dict = {}
        self.ca_qp = BaseQP(len(tickers), cost=COST)
        self.ca_h = np.zeros(len(tickers)) if ca_start is None else np.asarray(ca_start, dtype=float)
        self.ca_last = None                                 # (date, cost-aware weights, cash return)
        self.ca_cache: dict = {}

    def _family(self, goal: Goal) -> _Family:
        key = tuple(sorted(goal.excluded))
        if key not in self.families:
            members = [g for g in self.goals if tuple(sorted(g.excluded)) == key] or [goal]
            if goal.name not in {g.name for g in members}:
                members.append(goal)
            self.families[key] = _Family(members, self.cfg.controller_eta)
        return self.families[key]

    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: dict) -> pd.Series:
        fam = self._family(goal)
        d = pred["date"].iloc[0]
        if (goal.name, d) not in fam.cache:
            self._decide(fam, pred, ctx, d)
        return fam.cache[(goal.name, d)]

    def _decide(self, fam: _Family, pred, ctx, d) -> None:
        close = ctx["close"]
        n = len(self.tickers)
        p_prev, x_prev = np.zeros(n), np.zeros(len(fam.goals))
        if fam.last is not None:
            d0, p0, x0, cash0 = fam.last
            pos0 = close.index.get_loc(d0)
            px = close[self.tickers].iloc[pos0:pos0 + HORIZON + 1].ffill()
            r = px.pct_change().iloc[1:].fillna(0.0).to_numpy()
            rf = np.full(len(r), cash0 / HORIZON)
            growth = np.prod(1 + r, axis=0)
            vp = float(p0 @ growth)
            p_prev = p0 * growth / max(vp, 1e-12)
            for i, g in enumerate(fam.goals):
                c = float(np.prod(1 + rf))
                x_prev[i] = x0[i] * vp / (x0[i] * vp + (1 - x0[i]) * c)
                fam.controller.update(g, x0[i] * (vp - 1) + (1 - x0[i]) * (c - 1))
        z, valid, sig = stock_inputs(pred, self.tickers, pred["sigma_hat"])
        if d not in self.cov_cache:
            self.cov_cache[d] = full_covariance(close, pd.Series(sig, index=self.tickers), self.tickers)
        cov = self.cov_cache[d]
        ref = TRAIN_GAMMAS[REF_GAMMA_INDEX]
        if self.cfg.cost_aware_mix:
            base = self._cost_aware(d, close, cov, valid, ctx["cash_ret"])
        else:
            base = self.qp.solve(cov, self.mu_market, ctx["cash_ret"], ref, MAX_W * valid.astype(float), key=(d, ref))
        allowed = valid & ~np.array([is_excluded(t, fam.goals[0]) for t in self.tickers])
        miss = self._risk_miss(d, close, base_mix(base, valid), cov)
        t = lambda a, dt=torch.float32: torch.as_tensor(np.array(a), dtype=dt)[None]   # noqa: E731
        x_mix = _base_mix(t(base), t(allowed, torch.bool))
        gam = t([g.risk_aversion for g in fam.goals])
        kap = t([g.loss_aversion for g in fam.goals])
        ps, xs = [], []
        with torch.no_grad():
            for model in self.models:
                p, x, _, _ = family_step(model, t(z), t(pred[MARKET_COLS].iloc[0].to_numpy(float)), x_mix,
                                         t(allowed, torch.bool), t(cov), t(self.mu_market - ctx["cash_ret"])[0:1],
                                         t(p_prev), t(x_prev), gam, kap, self.cfg.use_band,
                                         miss=t(miss)[0:1], miss_input=self.cfg.use_miss,
                                         miss_rule=self.cfg.miss_rule)
                ps.append(p[0].numpy())
                xs.append(x[0].numpy())
        p, x = np.mean(ps, axis=0), np.mean(xs, axis=0)    # seed average keeps the order
        if self.cfg.use_controller:
            caps = fam.controller.caps()
            x = np.array([min(x[i], caps[g.name]) for i, g in enumerate(fam.goals)])
        for i, g in enumerate(fam.goals):
            w = pd.Series(x[i] * p, index=self.tickers)
            w = w[w > 1e-9]
            w["CASH"] = max(1.0 - float(w.sum()), 0.0)
            fam.cache[(g.name, d)] = w
        fam.last = (d, p, x, float(ctx["cash_ret"]))

    def _cost_aware(self, d, close, cov, valid, cash_ret) -> np.ndarray:
        """The cost-aware Markowitz (gamma = 9) portfolio at date d, along its own holdings path."""
        if d in self.ca_cache:
            return self.ca_cache[d]
        if self.ca_last is not None:
            d0, x0, cash0 = self.ca_last
            pos0 = close.index.get_loc(d0)
            r = close[self.tickers].iloc[pos0:pos0 + HORIZON + 1].ffill().pct_change().iloc[1:].fillna(0.0).to_numpy()
            self.ca_h = drift_holdings(x0, r, np.full(len(r), cash0 / HORIZON))
        x = self.ca_qp.solve(cov, self.mu_market, cash_ret, TRAIN_GAMMAS[REF_GAMMA_INDEX],
                             MAX_W * valid.astype(float), h=self.ca_h * valid)
        self.ca_last = (d, x, float(cash_ret))
        self.ca_cache[d] = x
        return x

    def _risk_miss(self, d, close, mix: np.ndarray, cov: np.ndarray) -> float:
        """Signal at date d, from the base mix's past predicted and realized variance (shared by families)."""
        if d in self.miss_cache:
            return self.miss_cache[d]
        if self.last_mix is not None:
            d0, mix0 = self.last_mix
            pos0 = close.index.get_loc(d0)
            r = close[self.tickers].iloc[pos0:pos0 + HORIZON + 1].ffill().pct_change().iloc[1:].fillna(0.0)
            self.rv.append(float(((r.to_numpy() @ mix0) ** 2).sum()))
        value = risk_miss_value(self.pv[:-1], self.rv[:-1])      # weeks t-2 and earlier, as in training
        self.pv.append(float(mix @ cov @ mix))
        self.last_mix = (d, mix)
        self.miss_cache[d] = value
        return value

