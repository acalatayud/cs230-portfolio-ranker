"""Published learned-portfolio methods, reimplemented for a like-for-like comparison in our backtest.

  DeepPPP  Simon, Weibels & Zimmermann (2025), Deep Parametric Portfolio Policies, Management Science.
           w_i = 1/N + f(x_i) / N with f a network of stock characteristics, demeaned across stocks,
           trained to maximize the investor's average utility. One model per investor.
  DLPO     Zhang, Zohren & Roberts (2020), Deep Learning for Portfolio Optimization, JFDS.
           An LSTM reads the last 50 daily returns of all assets and outputs softmax weights,
           trained to maximize the Sharpe ratio. One portfolio for every investor.

Adaptations, identical for every method in this repo: weekly decisions, long-only with at most 10%
per stock, 10 bp trading costs in the objective, early stopping on the dev year (2018).

Both papers' policies are fully invested in stocks (no cash asset). We report them as published, and also
"+ cash" versions, so the comparison is not won by holding cash alone:
  DeepPPP + cash  the same stock tilt times an invested share sigmoid(g(market features)), g a small network,
                  trained per investor on the same utility;
  DLPO + cash     a cash logit next to the stock logits (capped softmax), trained per investor on its utility
                  (the Sharpe ratio does not depend on the cash share), with the investor's exclusions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..config import MAX_W
from .layers import cap_renorm, capped_softmax

LOOKBACK = 50                           # DLPO: daily returns fed to the LSTM


class DeepPPPNet(nn.Module):
    """n_market > 0 adds the cash head: stock weights are scaled by sigmoid(g(m)), m the market features."""

    def __init__(self, n_features: int, n_market: int = 0):
        super().__init__()
        self.init_kwargs = dict(n_features=n_features, n_market=n_market)
        self.f = nn.Sequential(nn.Linear(n_features, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
        self.g = nn.Sequential(nn.Linear(n_market, 16), nn.ReLU(), nn.Linear(16, 1)) if n_market else None

    def forward(self, z, allowed, m=None):
        f = self.f(z).squeeze(-1)
        n = allowed.sum(-1, keepdim=True).clamp(min=1)
        f = f - (f * allowed).sum(-1, keepdim=True) / n                     # tilts sum to zero
        w = cap_renorm(torch.relu((1 + f) / n) * allowed, MAX_W)
        if self.g is None:
            return w
        return w * torch.sigmoid(self.g(m))                                 # (..., 1): invested share


class DLPONet(nn.Module):
    """cash=True adds a cash logit; the stock weights then sum to at most 1."""

    def __init__(self, n_assets: int, hidden: int = 64, cash: bool = False):
        super().__init__()
        self.init_kwargs = dict(n_assets=n_assets, hidden=hidden, cash=cash)
        self.cash = cash
        self.lstm = nn.LSTM(n_assets, hidden, batch_first=True)
        self.out = nn.Linear(hidden, n_assets + int(cash))

    def forward(self, x, allowed):
        _, (h, _) = self.lstm(x)
        s = self.out(h[-1])
        if not self.cash:
            return cap_renorm(torch.softmax(s.masked_fill(~allowed, float("-inf")), -1), MAX_W)
        keep = torch.cat([allowed, torch.ones_like(allowed[..., :1])], -1)
        return capped_softmax(s.masked_fill(~keep, float("-inf")), MAX_W)[..., :-1]


def return_windows(close: pd.DataFrame, dates, tickers: list[str], scale: float) -> np.ndarray:
    """(W, LOOKBACK, N) daily returns up to each decision date, divided by `scale`."""
    rets = close[tickers].sort_index().ffill(limit=5).pct_change()
    pos = pd.Series(np.arange(len(rets)), index=rets.index)
    out = np.stack([rets.iloc[pos[d] - LOOKBACK + 1:pos[d] + 1].fillna(0.0).to_numpy() for d in dates])
    return np.clip(out / scale, -5, 5).astype(np.float32)
