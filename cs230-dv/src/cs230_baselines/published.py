"""Published learned-portfolio methods, reimplemented for a like-for-like comparison in our backtest.

  DeepPPP  Simon, Weibels & Zimmermann (2025), Deep Parametric Portfolio Policies, Management Science.
           w_i = 1/N + f(x_i) / N with f a network of stock characteristics, demeaned across stocks,
           trained to maximize the investor's average utility. One model per investor.
  DLPO     Zhang, Zohren & Roberts (2020), Deep Learning for Portfolio Optimization, JFDS.
           An LSTM reads the last 50 daily returns of all assets and outputs softmax weights,
           trained to maximize the Sharpe ratio. One portfolio for every investor.

Adaptations, identical for every method in this repo: weekly decisions, long-only with at most 10%
per stock, 10 bp trading costs in the objective, early stopping on the dev year (2018).
Both papers' policies are fully invested in stocks (no cash asset); we keep that.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import COST, MAX_W
from .goals import Goal, is_excluded
from .ranker.certified import cap_renorm
from .ranker.data import STOCK_COLS, WeekData, stock_inputs
from .ranker.model import week_utility

log = logging.getLogger(__name__)
LOOKBACK = 50


def _excluded(goal: Goal, tickers: list[str]) -> np.ndarray:
    return np.array([is_excluded(t, goal) for t in tickers])


def _early_stopping(model, step, score, epochs: int, every: int, patience: int):
    """Full-batch training; keeps the parameters with the best dev score (higher is better)."""
    best, best_state, bad = score(), {k: v.clone() for k, v in model.state_dict().items()}, 0
    for epoch in range(1, epochs + 1):
        model.train()
        step()
        if epoch % every == 0:
            model.eval()
            s = score()
            if s > best + 1e-6:
                best, bad, best_state = s, 0, {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    return model.eval(), best, epoch


def _net_returns(w, r, rf, gamma=None, kappa=None):
    """Weekly utility and net returns of weights w (W,N) held in consecutive weeks."""
    h = torch.cat([torch.zeros_like(w[:1]), w[:-1].detach()], 0)
    W = len(w)
    gamma = torch.zeros(W) if gamma is None else torch.full((W,), float(gamma))
    kappa = torch.zeros(W) if kappa is None else torch.full((W,), float(kappa))
    U, _, Rw, _ = week_utility(w, h, r, rf, gamma, kappa, COST)
    return U, Rw


# Deep parametric portfolio policies ---------------------------------------------------------------
class DeepPPPNet(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n_features, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, z, allowed):
        f = self.f(z).squeeze(-1)
        n = allowed.sum(-1, keepdim=True).clamp(min=1)
        f = f - (f * allowed).sum(-1, keepdim=True) / n                     # tilts sum to zero
        w = torch.relu((1 + f) / n) * allowed
        return cap_renorm(w, MAX_W)


def train_deep_ppp(train: WeekData, dev: WeekData, goal: Goal, seed: int, epochs: int = 400):
    torch.manual_seed(seed)
    ex = torch.from_numpy(_excluded(goal, train.tickers))
    T = {k: torch.from_numpy(np.ascontiguousarray(getattr(train, k))) for k in ["z", "r", "rf"]}
    D = {k: torch.from_numpy(np.ascontiguousarray(getattr(dev, k))) for k in ["z", "r", "rf"]}
    ta, da = torch.from_numpy(train.valid) & ~ex, torch.from_numpy(dev.valid) & ~ex
    net = DeepPPPNet(len(STOCK_COLS) + 1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)

    def step():
        U, _ = _net_returns(net(T["z"], ta), T["r"], T["rf"], goal.risk_aversion, goal.loss_aversion)
        loss = -52 * U.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score():
        U, _ = _net_returns(net(D["z"], da), D["r"], D["rf"], goal.risk_aversion, goal.loss_aversion)
        return float(52 * U.mean())

    net, best, epochs_run = _early_stopping(net, step, score, epochs, every=5, patience=10)
    log.info("[DeepPPP] %s seed %d: %d epochs, dev CE %.1f%%", goal.name, seed, epochs_run, 100 * best)
    return net


class DeepPPPStrategy:
    name, goal_aware = "DeepPPP (Simon et al. 2025), one model per investor", True

    def __init__(self, models: dict[str, list[DeepPPPNet]], tickers: list[str]):
        self.models, self.tickers = models, tickers

    def weights(self, pred, current, goal, ctx):
        z, valid, _ = stock_inputs(pred, self.tickers, pred["sigma_hat"])
        allowed = torch.from_numpy(valid & ~_excluded(goal, self.tickers))[None]
        with torch.no_grad():
            w = np.mean([m(torch.from_numpy(z)[None], allowed)[0].numpy() for m in self.models[goal.name]], axis=0)
        out = pd.Series(w, index=self.tickers)
        return out[out > 1e-9]


# Deep learning for portfolio optimization ------------------------------------------------------------
class DLPONet(nn.Module):
    def __init__(self, n_assets: int, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(n_assets, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_assets)

    def forward(self, x, allowed):
        _, (h, _) = self.lstm(x)
        s = self.out(h[-1]).masked_fill(~allowed, float("-inf"))
        return cap_renorm(torch.softmax(s, -1), MAX_W)


def return_windows(close: pd.DataFrame, dates, tickers: list[str], scale: float) -> np.ndarray:
    """(W, LOOKBACK, N) daily returns up to each decision date, divided by `scale`."""
    rets = close[tickers].sort_index().ffill(limit=5).pct_change()
    pos = pd.Series(np.arange(len(rets)), index=rets.index)
    out = np.stack([rets.iloc[pos[d] - LOOKBACK + 1:pos[d] + 1].fillna(0.0).to_numpy() for d in dates])
    return np.clip(out / scale, -5, 5).astype(np.float32)


def _sharpe(Rw):
    return Rw.mean() / (Rw.std() + 1e-8) * np.sqrt(52)


def train_dlpo(train: WeekData, dev: WeekData, close: pd.DataFrame, scale: float, seed: int, epochs: int = 300):
    torch.manual_seed(seed)
    Xt = torch.from_numpy(return_windows(close, train.dates, train.tickers, scale))
    Xd = torch.from_numpy(return_windows(close, dev.dates, dev.tickers, scale))
    T = {k: torch.from_numpy(np.ascontiguousarray(getattr(train, k))) for k in ["r", "rf"]}
    D = {k: torch.from_numpy(np.ascontiguousarray(getattr(dev, k))) for k in ["r", "rf"]}
    ta, da = torch.from_numpy(train.valid), torch.from_numpy(dev.valid)
    net = DLPONet(len(train.tickers))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)

    def step():
        _, Rw = _net_returns(net(Xt, ta), T["r"], T["rf"])
        loss = -_sharpe(Rw)
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def score():
        _, Rw = _net_returns(net(Xd, da), D["r"], D["rf"])
        return float(_sharpe(Rw))

    net, best, epochs_run = _early_stopping(net, step, score, epochs, every=5, patience=10)
    log.info("[DLPO] seed %d: %d epochs, dev Sharpe %.2f", seed, epochs_run, best)
    return net


class DLPOStrategy:
    name, goal_aware = "DLPO LSTM (Zhang et al. 2020), one portfolio for all", False

    def __init__(self, models: list[DLPONet], tickers: list[str], scale: float):
        self.models, self.tickers, self.scale = models, tickers, scale

    def weights(self, pred, current, goal, ctx):
        d = pred["date"].iloc[0]
        x = torch.from_numpy(return_windows(ctx["close"], [d], self.tickers, self.scale))
        valid = torch.from_numpy(pred.reindex(self.tickers)[STOCK_COLS[0]].notna().to_numpy())[None]
        with torch.no_grad():
            w = np.mean([m(x, valid)[0].numpy() for m in self.models], axis=0)
        out = pd.Series(w, index=self.tickers)
        return out[out > 1e-9]


def fit_published(train: WeekData, dev: WeekData, close: pd.DataFrame, goals: list[Goal], seeds: int = 3):
    """Both published methods, trained on the same weeks as our ranker."""
    tickers = train.tickers
    scale = float(close[tickers].pct_change().loc[:train.dates[-1]].stack().std())
    ppp = {g.name: [train_deep_ppp(train, dev, g, s) for s in range(seeds)] for g in goals}
    dlpo = [train_dlpo(train, dev, close, scale, s) for s in range(seeds)]
    return [DeepPPPStrategy(ppp, tickers), DLPOStrategy(dlpo, tickers, scale)]
