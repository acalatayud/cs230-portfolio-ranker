"""The published baselines as strategies: as published (fully invested) and with a cash option per investor;
see model/published.py."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..data.weeks import MARKET_COLS, STOCK_COLS, excluded_mask, stock_inputs
from ..goals import Goal
from ..model.published import DeepPPPNet, DLPONet, return_windows
from .base import MarketContext

DEEP_PPP = "DeepPPP (Simon et al. 2025), one model per investor"
DEEP_PPP_CASH = "DeepPPP + cash, one model per investor"
DLPO = "DLPO LSTM (Zhang et al. 2020), one portfolio for all"
DLPO_CASH = "DLPO LSTM + cash, one model per investor"


def _series(w: np.ndarray, tickers: list[str]) -> pd.Series:
    out = pd.Series(w, index=tickers)
    out = out[out > 1e-9]
    out["CASH"] = max(1.0 - float(out.sum()), 0.0)
    return out


class DeepPPPStrategy:
    goal_aware = True

    def __init__(self, models: dict[str, list[DeepPPPNet]], tickers: list[str], name: str = DEEP_PPP):
        self.models, self.tickers, self.name = models, tickers, name

    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: MarketContext) -> pd.Series:
        z, valid, _ = stock_inputs(pred, self.tickers, pred["sigma_hat"])
        allowed = torch.from_numpy(valid & ~excluded_mask(goal, self.tickers))[None]
        m = torch.from_numpy(pred[MARKET_COLS].iloc[0].to_numpy(np.float32))[None]
        with torch.no_grad():
            w = np.mean([net(torch.from_numpy(z)[None], allowed, m)[0].numpy() for net in self.models[goal.name]],
                        axis=0)
        return _series(w, self.tickers)


class DLPOStrategy:
    """models a list: one portfolio for every investor (as published); a dict: one model per investor."""
    goal_aware = False

    def __init__(self, models: list[DLPONet] | dict[str, list[DLPONet]], tickers: list[str], scale: float,
                 name: str = DLPO):
        self.models, self.tickers, self.scale, self.name = models, tickers, scale, name
        self.goal_aware = isinstance(models, dict)

    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: MarketContext) -> pd.Series:
        d = pred["date"].iloc[0]
        x = torch.from_numpy(return_windows(ctx.close, [d], self.tickers, self.scale))
        valid = pred.reindex(self.tickers)[STOCK_COLS[0]].notna().to_numpy()
        nets = self.models[goal.name] if self.goal_aware else self.models
        if self.goal_aware:
            valid = valid & ~excluded_mask(goal, self.tickers)
        with torch.no_grad():
            w = np.mean([net(x, torch.from_numpy(np.array(valid))[None])[0].numpy() for net in nets], axis=0)
        return _series(w, self.tickers)
