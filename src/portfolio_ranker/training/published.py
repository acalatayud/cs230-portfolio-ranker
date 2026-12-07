"""Training the published baselines (DeepPPP, Zhang et al.'s DLPO) on the ranker's weeks; see model/published.py.

Each is trained as published (fully invested) and, by default, also with a cash option per investor, so the
comparison with goal-aware strategies that can hold cash is fair. Training turnover is measured against last
week's weights after drifting with prices, as in the backtest."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from ..config import COST
from ..data.weeks import STOCK_COLS, WeekData, excluded_mask
from ..goals import Goal
from ..model.loss import week_utility
from ..model.published import DeepPPPNet, DLPONet, return_windows
from .early_stopping import train_with_early_stopping

log = logging.getLogger(__name__)


def drifted_previous(w: torch.Tensor, r: torch.Tensor, rf: torch.Tensor) -> torch.Tensor:
    """Holdings at each decision when w (W,N) is held in consecutive weeks: last week's weights after drifting
    with that week's returns (all cash before the first week). No gradient flows through them."""
    with torch.no_grad():
        zeros = torch.zeros(len(w))
        _, end, _, _ = week_utility(w.detach(), torch.zeros_like(w), r, rf, zeros, zeros, COST)
    return torch.cat([torch.zeros_like(w[:1]), end[:-1]], 0)


def _net_returns(w, r, rf, gamma=None, kappa=None):
    """Weekly utility and net returns of weights w (W,N) held in consecutive weeks."""
    h = drifted_previous(w, r, rf)
    W = len(w)
    gamma = torch.zeros(W) if gamma is None else torch.full((W,), float(gamma))
    kappa = torch.zeros(W) if kappa is None else torch.full((W,), float(kappa))
    U, _, Rw, _ = week_utility(w, h, r, rf, gamma, kappa, COST)
    return U, Rw


def _arrays(weeks: WeekData, keys) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(np.ascontiguousarray(getattr(weeks, k))) for k in keys}


def train_deep_ppp(train: WeekData, dev: WeekData, goal: Goal, seed: int, epochs: int = 400, cash: bool = False):
    torch.manual_seed(seed)
    ex = torch.from_numpy(excluded_mask(goal, train.tickers))
    T, D = _arrays(train, ["z", "m", "r", "rf"]), _arrays(dev, ["z", "m", "r", "rf"])
    ta, da = torch.from_numpy(train.valid) & ~ex, torch.from_numpy(dev.valid) & ~ex
    net = DeepPPPNet(len(STOCK_COLS) + 1, n_market=T["m"].shape[1] if cash else 0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)

    def utility(A, allowed):
        return _net_returns(net(A["z"], allowed, A["m"]), A["r"], A["rf"], goal.risk_aversion, goal.loss_aversion)[0]

    def step():
        loss = -52 * utility(T, ta).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score():
        return float(52 * utility(D, da).mean())

    net, best, epochs_run = train_with_early_stopping(net, step, score, epochs, every=5, patience=10)
    log.info("[DeepPPP%s] %s seed %d: %d epochs, dev CE %.1f%%", " + cash" if cash else "", goal.name, seed,
             epochs_run, 100 * best)
    return net


def _sharpe(Rw):
    return Rw.mean() / (Rw.std() + 1e-8) * np.sqrt(52)


def train_dlpo(train: WeekData, dev: WeekData, close: pd.DataFrame, scale: float, seed: int, epochs: int = 300,
               goal: Goal | None = None):
    """goal None: as published (fully invested, Sharpe ratio, one portfolio for everyone). With a goal: the
    cash version, trained on that investor's utility, without the stocks the investor excludes."""
    torch.manual_seed(seed)
    Xt = torch.from_numpy(return_windows(close, train.dates, train.tickers, scale))
    Xd = torch.from_numpy(return_windows(close, dev.dates, dev.tickers, scale))
    T, D = _arrays(train, ["r", "rf"]), _arrays(dev, ["r", "rf"])
    ex = (torch.from_numpy(excluded_mask(goal, train.tickers)) if goal is not None
          else torch.zeros(len(train.tickers), dtype=torch.bool))
    ta, da = torch.from_numpy(train.valid) & ~ex, torch.from_numpy(dev.valid) & ~ex
    net = DLPONet(len(train.tickers), cash=goal is not None)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    def objective(X, A, allowed):
        if goal is None:
            return _sharpe(_net_returns(net(X, allowed), A["r"], A["rf"])[1])
        U, _ = _net_returns(net(X, allowed), A["r"], A["rf"], goal.risk_aversion, goal.loss_aversion)
        return 52 * U.mean()

    def step():
        loss = -objective(Xt, T, ta)
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score():
        return float(objective(Xd, D, da))

    net, best, epochs_run = train_with_early_stopping(net, step, score, epochs, every=5, patience=10)
    if goal is None:
        log.info("[DLPO] seed %d: %d epochs, dev Sharpe %.2f", seed, epochs_run, best)
    else:
        log.info("[DLPO + cash] %s seed %d: %d epochs, dev CE %.1f%%", goal.name, seed, epochs_run, 100 * best)
    return net


@dataclass
class PublishedModels:
    deep_ppp: dict[str, list[DeepPPPNet]]   # investor -> one network per seed
    dlpo: list[DLPONet]                     # one per seed, shared by every investor
    dlpo_scale: float                       # return scaling of the DLPO inputs (training weeks)
    deep_ppp_cash: dict[str, list[DeepPPPNet]] = field(default_factory=dict)   # investor -> one per seed
    dlpo_cash: dict[str, list[DLPONet]] = field(default_factory=dict)          # investor -> one per seed


def fit_published(train: WeekData, dev: WeekData, close: pd.DataFrame, goals: list[Goal],
                  seeds: int = 3, with_cash: bool = True) -> PublishedModels:
    """Both published methods, trained on the same weeks as our ranker (and their cash versions)."""
    tickers = train.tickers
    scale = float(close[tickers].pct_change().loc[:train.dates[-1]].stack().std())
    ppp = {g.name: [train_deep_ppp(train, dev, g, s) for s in range(seeds)] for g in goals}
    dlpo = [train_dlpo(train, dev, close, scale, s) for s in range(seeds)]
    models = PublishedModels(ppp, dlpo, scale)
    if with_cash:
        models.deep_ppp_cash = {g.name: [train_deep_ppp(train, dev, g, s, cash=True) for s in range(seeds)]
                                for g in goals}
        models.dlpo_cash = {g.name: [train_dlpo(train, dev, close, scale, s, goal=g) for s in range(seeds)]
                            for g in goals}
    return models
