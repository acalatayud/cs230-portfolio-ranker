"""The certified ranker (and DeepPPP) on the panel: weekly arrays, rollouts, training, walk-forward selection and
family decisions. The network, its one-week step and the loss-limit controller are the 37-stock ones
(model/certified.py, model/controller.py), so guarantees C1 and C2 hold unchanged: every new input (news,
earnings, forecasts) enters only the shared-mix tilt or the family-wide exposure / band heads.

Inputs at decision w (all point in time):
  z      stock features (panel/features.py), N x F
  m      market features standardized with earlier years, plus nothing else (rho and the risk-miss signal are
         added by the network)
  x      cost-aware Markowitz (gamma = 9) along its own holdings, the shared mix's starting point
  Sigma  Ledoit-Wolf correlations x sigma_hat, as A'A + diag(b^2); for the rollouts A is truncated to its top
         `rank` singular directions with the dropped part's variances moved to the diagonal (variances exact)
  miss   log(realized / predicted variance) of the base mix over the 13 weeks ending two weeks back
  gate   1 while the return forecast passes the skill test (panel/skill.py, guarantee C3), else 0: the forecast's
         tilt feature is zeroed while the gate is closed
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import torch

from ..data.weeks import TRAIN_GAMMAS, risk_miss
from ..goals import LOSS_AVERSION, Goal
from ..model.certified import CertifiedPolicy, family_step
from ..model.controller import LossLimitController
from ..model.loss import week_utility
from ..model.published import DeepPPPNet
from ..params import CertifiedConfig
from ..training.early_stopping import train_with_early_stopping
from .backtest import COST, hold_week
from .baselines import PluginQP, YearStats, covariance
from .data import Panel
from .features import standardize_by_year, week_features

log = logging.getLogger(__name__)
REF_GAMMA = TRAIN_GAMMAS[1]


@dataclass
class Inputs:
    use_news: bool = False
    use_earnings: bool = False
    sigma_key: str | None = None        # P.extra key of the volatility forecast (None: plain Ledoit-Wolf)
    alpha_key: str | None = None        # P.extra key of the return forecast used as a tilt feature
    rank: int = 40                      # factor rank kept for the rollouts
    gate: bool = True                   # skill gate on the return forecast (panel/skill.py), when one is given


def base_path(P: Panel, weeks: np.ndarray, stats: YearStats, sigma_key: str | None, rank: int = 40,
              cost: float = COST) -> dict:
    """Covariance factors, the cost-aware Markowitz (gamma = 9) path along its own holdings, next week's returns
    and the risk-miss inputs, for consecutive weeks. Shared by every policy using the same risk forecast."""
    N = P.n_stocks
    qp = PluginQP(N, 252, REF_GAMMA, cost)
    out = {k: [] for k in ["A", "b2", "x", "r", "rf", "mu", "nxt", "pv", "rv"]}
    hold: dict[int, float] = {}
    for k, w in enumerate(weeks):
        A, b = covariance(P, w, sigma_key)
        u = P.univ[w]
        h = np.array([hold.get(int(i), 0.0) for i in u])
        mu = stats.mu(w)
        x = qp.solve(np.full(N, mu), A, b, h, P.cash_known(w))
        r, rf = P.fwd(w, pad=True)
        _, end = hold_week(x, r, rf)
        hold = {int(i): float(e) for i, e in zip(u, end, strict=True) if e > 1e-9}
        _, s, vt = np.linalg.svd(A, full_matrices=False)
        Ak = s[:rank, None] * vt[:rank]
        b2 = b ** 2 + (A ** 2).sum(0) - (Ak ** 2).sum(0)
        mix = x / x.sum() if x.sum() > 1e-8 else np.full(N, 1 / N)
        out["A"].append(Ak.astype(np.float32))
        out["b2"].append(np.maximum(b2, 0).astype(np.float32))
        out["x"].append(x.astype(np.float32))
        out["r"].append(r.astype(np.float32))
        out["rf"].append(rf.astype(np.float32))
        out["mu"].append(np.float32(mu - P.cash_known(w)))
        out["pv"].append(float((A @ mix) @ (A @ mix) + (b ** 2 * mix ** 2).sum()))
        out["rv"].append(float(((r @ mix) ** 2).sum()))
        if k + 1 < len(weeks):
            pos = {t: i for i, t in enumerate(u)}
            out["nxt"].append(np.array([pos.get(t, -1) for t in P.univ[weeks[k + 1]]]))
        else:
            out["nxt"].append(np.full(N, -1))
    base = {k: np.stack(v) for k, v in out.items() if k not in ("pv", "rv")}
    base["miss"] = risk_miss(np.array(out["pv"]), np.array(out["rv"]))
    return base


def build_arrays(P: Panel, weeks: np.ndarray, stats: YearStats, inp: Inputs, cost: float = COST,
                 device: str = "cpu", base: dict | None = None, gate=None) -> dict:
    """Tensors for consecutive weeks: the base path (computed here unless given) plus the inputs' features.
    With a return forecast and a skill gate, T["gate"] holds 1 for the weeks where the gate is open: the
    forecast's feature (the last stock column) is zeroed in the other weeks whenever the policy is scored or
    decides (step(..., gated=True)). Training rollouts see the feature in every week, so its tilt weight is
    learned from the whole history; the gate, which every investor of a family shares, decides when it acts."""
    base = base if base is not None else base_path(P, weeks, stats, inp.sigma_key, inp.rank, cost)
    z, m = zip(*(week_features(P, w, inp.use_news, inp.use_earnings, inp.alpha_key) for w in weeks), strict=True)
    T = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in base.items()}
    if inp.alpha_key and inp.gate and gate is not None:
        T["gate"] = torch.from_numpy(gate.open[np.asarray(weeks)].astype(np.float32)).to(device)
    T["z"] = torch.from_numpy(np.stack(z)).to(device)
    T["m"] = torch.from_numpy(standardize_by_year(P, np.stack(m), weeks)).to(device)
    T["weeks"] = np.asarray(weeks)
    return T


def _cov(T, t):
    A, b2 = T["A"][t], T["b2"][t]
    return lambda q: (torch.einsum("bkn,bn->bk", A, q) ** 2).sum(1) + (b2 * q ** 2).sum(1)


def step(model, T, t, p, x, gam, kap, cfg: CertifiedConfig, gated: bool = False):
    z = T["z"][t]
    if gated and "gate" in T:
        z = torch.cat([z[..., :-1], z[..., -1:] * T["gate"][t][:, None, None]], -1)
    xm = T["x"][t] / T["x"][t].sum(1, keepdim=True).clamp(min=1e-12)
    zero = T["x"][t].sum(1, keepdim=True) <= 1e-8                             # base in cash: uniform mix
    xm = torch.where(zero, torch.full_like(xm, 1.0 / xm.shape[1]), xm)
    allowed = torch.ones_like(xm, dtype=torch.bool)
    out = family_step(model, z, T["m"][t], xm, allowed, _cov(T, t), T["mu"][t], p, x, gam, kap,
                      cfg.use_band, miss=T["miss"][t], miss_input=cfg.use_miss, miss_rule=cfg.miss_rule)
    return out, xm


def carry(p, x, r, rf, nxt):
    """Drift a week, then move to next week's universe (stocks that leave are sold into cash)."""
    growth = torch.prod(1 + r, 1)
    vp = (p * growth).sum(1, keepdim=True)
    cash = torch.prod(1 + rf, 1)[:, None]
    pd_ = p * growth / vp.clamp(min=1e-12)
    xd = x * vp / (x * vp + (1 - x) * cash)
    keep = torch.where(nxt >= 0, torch.gather(pd_, 1, nxt.clamp(min=0)), torch.zeros_like(pd_))
    s = keep.sum(1, keepdim=True)
    return keep / s.clamp(min=1e-12), xd * s, xd * (1 - s)


def rollout(model, T, starts, K, cfg, invested=None, kappa=None, gated: bool = False):
    """Utility (K, B*G) and target-to-base distance (K, B) of B families of the 4 training investors."""
    dev = T["x"].device
    Bn, G = len(starts), len(TRAIN_GAMMAS)
    gam = torch.tensor(TRAIN_GAMMAS, dtype=torch.float32, device=dev).expand(Bn, G)
    kap = (torch.zeros(Bn, device=dev) if kappa is None else kappa)[:, None].expand(Bn, G)
    N = T["x"].shape[1]
    p, x = torch.zeros(Bn, N, device=dev), torch.zeros(Bn, G, device=dev)
    if invested is not None:
        x0 = T["x"][starts]
        p = x0 / x0.sum(1, keepdim=True).clamp(min=1e-12) * invested[:, None]
        x = x0.sum(1, keepdim=True).expand(Bn, G) * invested[:, None]
    sold = torch.zeros(Bn, G, device=dev)
    U_all, dev_all = [], []
    for k in range(K):
        t = starts + k
        (pn, xn, pt, _), xm = step(model, T, t, p, x, gam, kap, cfg, gated)
        h = (x[:, :, None] * p[:, None, :]).reshape(Bn * G, -1)
        w = (xn[:, :, None] * pn[:, None, :]).reshape(Bn * G, -1)
        U, _, _, _ = week_utility(w, h, T["r"][t].repeat_interleave(G, 0), T["rf"][t].repeat_interleave(G, 0),
                                  gam.reshape(-1), kap.reshape(-1), COST)
        U_all.append(U - COST * sold.reshape(-1))
        dev_all.append((pt - xm).abs().sum(1))
        p, x, sold = carry(pn, xn, T["r"][t], T["rf"][t], T["nxt"][t])
    return torch.stack(U_all), torch.stack(dev_all)


@torch.no_grad()
def held_loss(model, T, lo: int, hi: int, cfg) -> float:
    """Loss on weeks [lo, hi) simulated from cash, for a risk-neutral-to-loss family and a loss-averse one."""
    model.eval()
    starts = torch.tensor([lo, lo], device=T["x"].device)
    kappa = torch.tensor([0.0, LOSS_AVERSION], device=T["x"].device)
    U, dv = rollout(model, T, starts, hi - lo, cfg, kappa=kappa, gated=True)
    return float(-52 * U.mean() + cfg.deviation_weight * dv.mean())


def train_policy(T, fit: tuple[int, int], cfg: CertifiedConfig, seed: int, held: tuple[int, int] | None = None):
    """Train on rollouts starting inside fit = [lo, hi) (array positions); with held, score every epoch there
    (epoch 0 = untrained). Keeps the last epoch (fixed-length training). Returns (model, held losses)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CertifiedPolicy(T["z"].shape[2], T["m"].shape[1], d=cfg.hidden, dropout=cfg.dropout,
                            mix_arch=cfg.mix_arch).to(T["x"].device)
    pol = [p for n, p in model.named_parameters() if n.split(".")[0] in ("expo", "band")]
    rest = [p for n, p in model.named_parameters() if n.split(".")[0] not in ("expo", "band")]
    opt = torch.optim.Adam([{"params": rest}, {"params": pol, "lr": cfg.lr * cfg.policy_lr_mult}],
                           lr=cfg.lr, weight_decay=cfg.weight_decay)
    losses = [held_loss(model, T, *held, cfg)] if held else []
    lo, hi = fit
    dev = T["x"].device
    for _ in range(cfg.max_epochs):
        model.train()
        for _ in range(cfg.steps_per_epoch):
            starts = torch.from_numpy(rng.integers(lo, hi - cfg.rollout_weeks + 1, cfg.batch_starts)).to(dev)
            invested = torch.from_numpy((rng.random(cfg.batch_starts) < cfg.p_start_invested)
                                        .astype(np.float32)).to(dev)
            kappa = torch.from_numpy(np.where(rng.random(cfg.batch_starts) < cfg.p_loss_averse, LOSS_AVERSION,
                                              0.0).astype(np.float32)).to(dev)
            U, dv = rollout(model, T, starts, cfg.rollout_weeks, cfg, invested, kappa)
            loss = -52 * U.mean() + cfg.deviation_weight * dv.mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if held:
            losses.append(held_loss(model, T, *held, cfg))
    return model.eval(), losses


def positions(T, weeks) -> tuple[int, int]:
    """Array positions [lo, hi) of a contiguous set of panel weeks."""
    pos = {int(w): i for i, w in enumerate(T["weeks"])}
    idx = [pos[int(w)] for w in weeks if int(w) in pos]
    return (min(idx), max(idx) + 1) if idx else (0, 0)


def walk_forward(T, P: Panel, year: int, cfg: CertifiedConfig, candidates: dict, fold_years: int, epochs: int,
                 seeds: int, start: int = 0, seed: int = 0) -> tuple[str, int, pd.DataFrame]:
    """Choose candidate and epoch count for evaluation year `year`: for each of the fold_years years before it,
    train on all weeks ending before that year and score each epoch on it (seeds seed, ..., seed + seeds - 1)."""
    rows = []
    for fy in range(year - fold_years, year):
        fit = (start, positions(T, P.weeks_between(P.date(0), f"{fy - 1}-12-31"))[1])
        held = positions(T, P.year_weeks(fy))
        if fit[1] - fit[0] < 2 * cfg.rollout_weeks or held[1] <= held[0]:
            continue
        for name, over in candidates.items():
            c = replace(cfg, **over, max_epochs=epochs)
            for s in range(seed, seed + seeds):
                _, losses = train_policy(T, fit, c, s, held)
                rows += [dict(eval_year=year, fold_year=fy, candidate=name, seed=s, epoch=e, loss=v)
                         for e, v in enumerate(losses)]
    table = pd.DataFrame(rows)
    if table.empty:
        return next(iter(candidates)), 0, table
    best, epoch = table.groupby(["candidate", "epoch"])["loss"].mean().idxmin()
    return best, int(epoch), table


class FamilyState:
    """Executed mix, exposures and loss-limit controller of the evaluated investors, carried across years."""

    def __init__(self, goals: list[Goal], N: int, eta: float, device="cpu"):
        self.goals = goals
        self.p = torch.zeros(1, N, device=device)
        self.x = torch.zeros(1, len(goals), device=device)
        self.ctrl = LossLimitController(goals, eta)


@torch.no_grad()
def decide(models, T, rng_pos: tuple[int, int], cfg: CertifiedConfig, state: FamilyState) -> dict:
    """Weights for every evaluated investor and week in [lo, hi): {(goal name, panel week): x}."""
    dev = T["x"].device
    gam = torch.tensor([[g.risk_aversion for g in state.goals]], device=dev)
    kap = torch.tensor([[g.loss_aversion for g in state.goals]], device=dev)
    out = {}
    for k in range(*rng_pos):
        t = torch.tensor([k], device=dev)
        ps, xs = [], []
        for m in models:
            (pn, xn, _, _), _ = step(m, T, t, state.p, state.x, gam, kap, cfg, gated=True)
            ps.append(pn)
            xs.append(xn)
        pn, xn = torch.stack(ps).mean(0), torch.stack(xs).mean(0)             # seed average keeps the order
        if cfg.use_controller:
            caps = state.ctrl.caps()
            xn = torch.minimum(xn, torch.tensor([[caps[g.name] for g in state.goals]], device=dev))
        w = int(T["weeks"][k])
        for i, g in enumerate(state.goals):
            out[(g.name, w)] = (xn[0, i] * pn[0]).cpu().numpy().astype(np.float64)
        growth = torch.prod(1 + T["r"][k], 0)
        vp = float((pn[0] * growth).sum())
        c = float(torch.prod(1 + T["rf"][k]))
        for i, g in enumerate(state.goals):
            xi = float(xn[0, i])
            state.ctrl.update(g, xi * (vp - 1) + (1 - xi) * (c - 1))
        state.p, state.x, _ = carry(pn, xn, T["r"][k][None], T["rf"][k][None], T["nxt"][k][None])
    return out


# ---------------------------------------------------------------- DeepPPP on the panel

def _drifted_carried(w, r, rf, nxt):
    """Previous week's weights after drifting, in this week's universe (turnover reference, no gradient)."""
    with torch.no_grad():
        zeros = torch.zeros(len(w), device=w.device)
        _, end, _, _ = week_utility(w.detach(), torch.zeros_like(w), r, rf, zeros, zeros, COST)
        prev = torch.where(nxt[:-1] >= 0, torch.gather(end[:-1], 1, nxt[:-1].clamp(min=0)), torch.zeros_like(w[1:]))
    return torch.cat([torch.zeros_like(w[:1]), prev], 0)


def train_deep_ppp(T, fit: tuple[int, int], dev: tuple[int, int], goal: Goal, seed: int, cash: bool,
                   epochs: int = 400):
    """DeepPPP (Simon et al. 2025) for one investor; cash=True adds the invested-share head (model/published.py)."""
    torch.manual_seed(seed)
    net = DeepPPPNet(T["z"].shape[2], n_market=T["m"].shape[1] if cash else 0).to(T["x"].device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)

    def utility(lo, hi):
        z, m = T["z"][lo:hi], T["m"][lo:hi]
        w = net(z, torch.ones(z.shape[:2], dtype=torch.bool, device=z.device), m)
        n = len(w)
        h = _drifted_carried(w, T["r"][lo:hi], T["rf"][lo:hi], T["nxt"][lo:hi])
        U, _, _, _ = week_utility(w, h, T["r"][lo:hi], T["rf"][lo:hi],
                                  torch.full((n,), goal.risk_aversion, device=z.device),
                                  torch.full((n,), goal.loss_aversion, device=z.device), COST)
        return U

    def step_():
        loss = -52 * utility(*fit).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score():
        return float(52 * utility(*dev).mean())

    net, _, _ = train_with_early_stopping(net, step_, score, epochs, every=5, patience=10)
    return net


@torch.no_grad()
def deep_ppp_weights(nets, T, k: int) -> np.ndarray:
    z, m = T["z"][k:k + 1], T["m"][k:k + 1]
    allowed = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
    return np.mean([n(z, allowed, m)[0].cpu().numpy() for n in nets], axis=0).astype(np.float64)
