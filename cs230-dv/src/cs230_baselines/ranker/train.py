"""Training the penalty-based ranker on K-week rollouts of its own holdings (gradients flow
through the holdings), with cross-fitted risk inputs. Loss:
    -52 mean(U) + lambda_c 52 consistency violations + lambda_dd drawdown breaches
    + lambda_x |target mix - base mix|_1
Early stopping on the dev year, simulated from cash as in evaluation."""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass

import numpy as np
import torch

from ..config import COST, MAX_W
from ..goals import GOALS, LOSS_AVERSION
from .data import _LOG_G, STOCK_COLS, TRAIN_GAMMAS, WeekData, excluded_mask
from .model import GoalRanker, week_utility

log = logging.getLogger(__name__)
ESG_GOAL = next(g for g in GOALS if g.excluded)
LIMITS = {g.risk_aversion: g.max_drawdown for g in GOALS if not g.excluded}


@dataclass
class RankerConfig:
    rollout_weeks: int = 13
    batch_starts: int = 32
    steps_per_epoch: int = 50
    max_epochs: int = 40
    patience: int = 6
    lr: float = 3e-4
    weight_decay: float = 1e-4
    hidden: int = 32
    dropout: float = 0.2
    consistency_weight: float = 10.0
    drawdown_weight: float = 1.0
    deviation_weight: float = 0.5
    policy_lr_mult: float = 10.0     # band, cash and FiLM heads
    band: float = 0.02               # initial no-trade band
    max_turnover: float | None = 0.25
    use_gate: bool = True               # no-trade band on/off
    own_holdings: bool = True           # False: milestone ranker (base holdings)
    p_exclusion: float = 0.25
    p_loss_averse: float = 0.25
    p_start_invested: float = 0.5


def _tensors(d: WeekData) -> dict[str, torch.Tensor]:
    t = {k: torch.from_numpy(np.ascontiguousarray(getattr(d, k))) for k in ["z", "m", "cov", "r", "rf", "base"]}
    t["valid"] = torch.from_numpy(d.valid)
    t["esg"] = torch.from_numpy(excluded_mask(ESG_GOAL, d.tickers))
    return t


def rollout(model: GoalRanker, T: dict, starts: torch.Tensor, K: int, excl: torch.Tensor, kappa: torch.Tensor,
            dd0: torch.Tensor, invested: torch.Tensor, cfg: RankerConfig):
    """Simulate K weeks for B start weeks x G training investors. Returns per-week (K, B*G) utility,
    (K, B) consistency violations, (K, B*G) drawdown-limit breaches, (K, B*G) turnover and
    (K, B*G) distance |target - base|_1."""
    G, B = len(TRAIN_GAMMAS), len(starts)
    gam = torch.tensor(TRAIN_GAMMAS, dtype=torch.float32).repeat(B)
    lim = torch.tensor([LIMITS[g] for g in TRAIN_GAMMAS], dtype=torch.float32).repeat(B)
    glog = (torch.log(gam) - float(_LOG_G.mean())) / float(_LOG_G.std())
    kap, ex = kappa.repeat_interleave(G), excl.repeat_interleave(G)
    t0, gi = starts.repeat_interleave(G), torch.arange(G).repeat(B)
    h = T["base"][t0, gi] * invested.repeat_interleave(G)[:, None]
    wealth = torch.ones(B * G)
    peak = 1.0 / (1.0 - dd0.reshape(-1))
    U_all, cons_all, dd_all, to_all, dev_all = [], [], [], [], []
    for k in range(K):
        t = t0 + k
        allowed = T["valid"][t] & ~(ex[:, None] & T["esg"][None])
        dd = 1 - wealth / peak
        g = torch.stack([glog, kap * 5, ex.float(), lim * 4, torch.clamp(dd / lim, max=2.0)], -1)
        x = T["base"][t, gi]
        if not cfg.own_holdings:
            h = x.detach()
        w, target, _ = model(T["z"][t], T["m"][t], x, h, g, allowed, MAX_W, cfg.use_gate, cfg.max_turnover)
        xa = x * allowed
        mix = lambda v: v / v.sum(1, keepdim=True).clamp(min=1e-6)   # noqa: E731
        dev_all.append((mix(target) - mix(xa)).abs().sum(1))
        U, end, Rw, turnover = week_utility(w, h, T["r"][t], T["rf"][t], gam, kap, COST)
        V = torch.einsum("bn,bnm,bm->b", w, T["cov"][t], w).view(B, G)
        cons_all.append(torch.relu(V[:, 1:] - V[:, :-1]).sum(1))
        wealth = wealth * (1 + Rw)
        peak = torch.maximum(peak, wealth)
        dd_all.append(torch.relu(1 - wealth / peak - lim))
        U_all.append(U)
        to_all.append(turnover)
        h = end
    return (torch.stack(U_all), torch.stack(cons_all), torch.stack(dd_all), torch.stack(to_all),
            torch.stack(dev_all))


def _loss(U, cons, dd, deviation, cfg: RankerConfig):
    return (-52 * U.mean() + cfg.consistency_weight * 52 * cons.mean() + cfg.drawdown_weight * dd.mean()
            + cfg.deviation_weight * deviation.mean())


def _sample(W: int, cfg: RankerConfig, rng: np.random.Generator):
    B = cfg.batch_starts
    starts = torch.from_numpy(rng.integers(0, W - cfg.rollout_weeks + 1, B))
    excl = torch.from_numpy(rng.random(B) < cfg.p_exclusion)
    kappa = torch.from_numpy(np.where(rng.random(B) < cfg.p_loss_averse, LOSS_AVERSION, 0.0).astype(np.float32))
    limits = np.array([LIMITS[g] for g in TRAIN_GAMMAS])
    dd0 = rng.uniform(0, 1, (B, len(TRAIN_GAMMAS))) * limits * (rng.random((B, 1)) < 0.5)
    invested = torch.from_numpy((rng.random(B) < cfg.p_start_invested).astype(np.float32))
    return starts, excl, kappa, torch.from_numpy(dd0.astype(np.float32)), invested


@torch.no_grad()
def evaluate_dev(model: GoalRanker, T: dict, cfg: RankerConfig) -> dict:
    """Whole dev year from cash for the training investors: plain, with exclusions, loss-averse."""
    W = T["z"].shape[0]
    configs = [(False, 0.0), (True, 0.0), (False, LOSS_AVERSION)]
    starts = torch.zeros(len(configs), dtype=torch.long)
    excl = torch.tensor([c[0] for c in configs])
    kappa = torch.tensor([c[1] for c in configs], dtype=torch.float32)
    dd0 = torch.zeros(len(configs), len(TRAIN_GAMMAS))
    U, cons, dd, to, dev = rollout(model.eval(), T, starts, W, excl, kappa, dd0, torch.zeros(len(configs)),
                                   RankerConfig(**{**asdict(cfg), "own_holdings": True}))
    ce = (52 * U.mean(0)).view(len(configs), -1)[0]
    return {"loss": float(_loss(U, cons, dd, dev, cfg)), "turnover": float(to.mean()),
            "deviation": float(dev.mean()),
            **{f"dev_CE_gamma{int(g)}": float(c) for g, c in zip(TRAIN_GAMMAS, ce, strict=True)}}


def train_ranker(train: WeekData, dev: WeekData, cfg: RankerConfig, seed: int):
    """Returns (best model on dev, per-epoch history)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    T, D = _tensors(train), _tensors(dev)
    model = GoalRanker(len(STOCK_COLS) + 1, T["m"].shape[1], d=cfg.hidden, dropout=cfg.dropout, band=cfg.band)
    policy = [p for n, p in model.named_parameters() if n.split(".")[0] in ("gate", "cash", "film")]
    stock = [p for n, p in model.named_parameters() if n.split(".")[0] not in ("gate", "cash", "film")]
    opt = torch.optim.Adam([{"params": stock}, {"params": policy, "lr": cfg.lr * cfg.policy_lr_mult}],
                           lr=cfg.lr, weight_decay=cfg.weight_decay)
    start = evaluate_dev(model, D, cfg)
    best, best_state, bad, history = start["loss"], None, 0, [{"epoch": 0, **start}]
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    W = T["z"].shape[0]
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        losses = []
        for _ in range(cfg.steps_per_epoch):
            starts, excl, kappa, dd0, invested = _sample(W, cfg, rng)
            U, cons, dd, _, deviation = rollout(model, T, starts, cfg.rollout_weeks, excl, kappa, dd0, invested, cfg)
            loss = _loss(U, cons, dd, deviation, cfg)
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
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    log.info("[ranker] seed %d: %d epochs, best dev loss %.4f (untrained %.4f)", seed, epoch, best, start["loss"])
    return model.eval(), history
