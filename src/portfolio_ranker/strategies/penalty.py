"""The penalty-based ranker (v1) as a strategy."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ..config import MAX_W
from ..covariance import full_covariance
from ..data.weeks import MARKET_COLS, excluded_mask, goal_vector, stock_inputs
from ..goals import Goal
from ..model.base_qp import BaseQP
from ..model.penalty import GoalRanker
from ..params import RankerConfig
from .base import MarketContext


class RankerStrategy:
    """Seed-averaged ranker; the base portfolio is solved for the investor's own gamma."""
    goal_aware = True

    def __init__(self, name: str, models: list[GoalRanker], tickers: list[str], mu_market: float,
                 cfg: RankerConfig, qp: BaseQP, cov_cache: dict, cap: float = MAX_W):
        self.name, self.models, self.tickers, self.mu_market, self.cfg = name, models, tickers, mu_market, cfg
        self.qp, self.cov_cache, self.cap = qp, cov_cache, cap

    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: MarketContext) -> pd.Series:
        d = pred["date"].iloc[0]
        z, valid, sig = stock_inputs(pred, self.tickers, pred["sigma_hat"])
        if d not in self.cov_cache:
            self.cov_cache[d] = full_covariance(ctx.close, pd.Series(sig, index=self.tickers), self.tickers)
        cov = self.cov_cache[d]
        x = self.qp.solve(cov, self.mu_market, ctx.cash_ret, goal.risk_aversion, self.cap * valid.astype(float),
                          key=(d, goal.risk_aversion))
        allowed = valid & ~excluded_mask(goal, self.tickers)
        h = current.reindex(self.tickers).fillna(0.0).to_numpy()
        t = lambda a, dt=torch.float32: torch.as_tensor(np.array(a), dtype=dt)[None]   # noqa: E731
        inputs = (t(z), t(pred[MARKET_COLS].iloc[0].to_numpy(float)), t(x), t(h),
                  t(goal_vector(goal, ctx.drawdown)), t(allowed, torch.bool))
        with torch.no_grad():
            w = np.mean([m(*inputs, self.cap, self.cfg.use_gate, self.cfg.max_turnover)[0][0].numpy()
                         for m in self.models], axis=0)
        out = pd.Series(w, index=self.tickers)
        out = out[out > 1e-6]
        out["CASH"] = max(1.0 - float(out.sum()), 0.0)
        return out
