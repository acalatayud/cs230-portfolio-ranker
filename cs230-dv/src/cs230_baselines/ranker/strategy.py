"""The penalty-based ranker as a backtest strategy."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..config import MAX_W
from ..covariance import full_covariance
from ..goals import Goal
from .base import BaseQP
from .data import MARKET_COLS, excluded_mask, goal_vector, stock_inputs
from .model import GoalRanker
from .train import RankerConfig


class RankerStrategy:
    """Seed-averaged ranker; the base portfolio is solved for the investor's own gamma."""
    goal_aware = True

    def __init__(self, name: str, models: list[GoalRanker], tickers: list[str], mu_market: float,
                 cfg: RankerConfig, qp: BaseQP, cov_cache: dict):
        self.name, self.models, self.tickers, self.mu_market, self.cfg = name, models, tickers, mu_market, cfg
        self.qp, self.cov_cache = qp, cov_cache

    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: dict) -> pd.Series:
        d = pred["date"].iloc[0]
        z, valid, sig = stock_inputs(pred, self.tickers, pred["sigma_hat"])
        if d not in self.cov_cache:
            self.cov_cache[d] = full_covariance(ctx["close"], pd.Series(sig, index=self.tickers), self.tickers)
        cov = self.cov_cache[d]
        x = self.qp.solve(cov, self.mu_market, ctx["cash_ret"], goal.risk_aversion, MAX_W * valid.astype(float),
                          key=(d, goal.risk_aversion))
        allowed = valid & ~excluded_mask(goal, self.tickers)
        h = current.reindex(self.tickers).fillna(0.0).to_numpy()
        t = lambda a, dt=torch.float32: torch.as_tensor(np.array(a), dtype=dt)[None]   # noqa: E731
        inputs = (t(z), t(pred[MARKET_COLS].iloc[0].to_numpy(float)), t(x), t(h),
                  t(goal_vector(goal, ctx.get("drawdown", 0.0))), t(allowed, torch.bool))
        with torch.no_grad():
            w = np.mean([m(*inputs, MAX_W, self.cfg.use_gate, self.cfg.max_turnover)[0][0].numpy()
                         for m in self.models], axis=0)
        out = pd.Series(w, index=self.tickers)
        out = out[out > 1e-6]
        out["CASH"] = max(1.0 - float(out.sum()), 0.0)
        return out
