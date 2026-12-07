"""Baseline strategies (see base.Strategy for the interface)."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..config import COST, HORIZON, MARKET, N_DROP, TOP_K
from ..covariance import forecast_covariance
from ..data.features import holding_days, holding_window
from ..goals import Goal, is_excluded
from .base import MarketContext, as_weights

log = logging.getLogger(__name__)


class AllCash:
    name, goal_aware = "All cash", False
    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: MarketContext) -> pd.Series:
        return as_weights({"CASH": 1.0})


class BuyAndHold:
    """Equal weight in every stock once, then never trade (goal-blind)."""
    name, goal_aware = "Buy-and-hold (equal weight)", False
    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: MarketContext) -> pd.Series:
        if current.drop("CASH", errors="ignore").sum() > 0:
            return current
        return as_weights({t: 1 / len(pred) for t in pred.index})


class TopKDropout:
    """Qlib-style top-k strategy (goal-blind): hold the TOP_K stocks with the
    highest forecast, replacing at most N_DROP holdings per week."""
    goal_aware = False

    def __init__(self, forecaster_name: str, top_k: int = TOP_K, n_drop: int = N_DROP):
        self.name = f"Top-{top_k} dropout + {forecaster_name}"
        self.top_k, self.n_drop = top_k, n_drop

    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: MarketContext) -> pd.Series:
        ranked = pred["score"].sort_values(ascending=False)
        held = [t for t in current.index if t != "CASH" and t in ranked.index]
        if not held:
            keep = list(ranked.index[:self.top_k])
        else:
            held = sorted(held, key=lambda t: ranked[t], reverse=True)
            keep = held[:max(len(held) - self.n_drop, 0)]
            for t in ranked.index:
                if len(keep) >= self.top_k:
                    break
                if t not in keep:
                    keep.append(t)
        return as_weights({t: 1 / len(keep) for t in keep})


class SpyCash:
    """Goal-aware index baseline (milestone): SPY + cash, rebalanced weekly to the equity share
    min(1, ratio / gamma), where ratio = mean weekly SPY excess return / mean weekly sum of squared
    daily returns over the training years (the share that maximizes the investor score)."""
    name, goal_aware = "SPY + cash", True

    def __init__(self, ratio: float, ticker: str = MARKET):
        self.ratio, self.ticker = ratio, ticker

    @staticmethod
    def fit_ratio(close: pd.DataFrame, rf: pd.Series, train_dates, ticker: str = MARKET) -> float:
        """Mean weekly SPY excess return / mean weekly sum of squared daily returns over training weeks."""
        r = close[ticker].sort_index().ffill().pct_change()
        pos = pd.Series(np.arange(len(r)), index=r.index)
        hdays = holding_days(r.index)
        ex, v = [], []
        for d in train_dates:
            p, n = pos[d], holding_window(hdays, d)
            s, f = r.iloc[p + 1:p + 1 + n].to_numpy(), rf.iloc[p + 1:p + 1 + n].to_numpy()
            ex.append(np.prod(1 + s) - 1 - f.sum())
            v.append((s ** 2).sum())
        return float(np.mean(ex) / np.mean(v))

    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: MarketContext) -> pd.Series:
        share = min(1.0, max(self.ratio / goal.risk_aversion, 0.0))
        return as_weights({self.ticker: share, "CASH": 1.0 - share})


class RuleBasedRanker:
    """Goal-aware hand-made rule: score every allowed stock by
    r_hat - lambda/2 * sigma_hat^2 - cost of buying it (0 if already held), and hold the
    best ones that beat cash, at most 1/max_weight of them, each at max_weight; the rest in cash.
    This is the simple rule a learned ranker has to beat."""
    goal_aware = True

    def __init__(self, forecaster_name: str, cost: float = COST):
        self.name = f"Rule-based ranker + {forecaster_name}"
        self.cost = cost

    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: MarketContext) -> pd.Series:
        allowed = pred[[not is_excluded(t, goal) for t in pred.index]]
        held = current.drop("CASH", errors="ignore")
        held = set(held[held > 1e-6].index)
        buy_cost = np.array([0.0 if t in held else 2 * self.cost for t in allowed.index])   # buy now, sell later
        score = allowed["r_hat"] - goal.risk_aversion / 2 * allowed["sigma_hat"] ** 2 - buy_cost
        n = int(round(1 / goal.max_weight))
        best = score[score > ctx.cash_ret].nlargest(n).index
        w = {t: goal.max_weight for t in best}
        w["CASH"] = 1.0 - goal.max_weight * len(best)
        return as_weights(w)


class MeanVariance:
    """Goal-aware Markowitz baseline (PyPortfolioOpt):
        max  mu'w + r_cash w_cash - gamma/2 w'Sigma w - COST |w - h|_1
    with no short positions, max_weight per stock, excluded stocks set to zero and cash
    as a risk-free asset (the milestone's formulation).
      mu = "forecast"   : r_hat from the return forecaster (equal for every stock with no skill)
           "historical" : trailing mean return over `lookback` days (textbook Markowitz)
      sigma = "forecast"   : Ledoit-Wolf correlations rescaled to the risk model's sigma_hat
              "historical" : Ledoit-Wolf covariance of the last `lookback` days"""
    goal_aware = True

    def __init__(self, name: str, mu: str = "forecast", sigma: str = "forecast", lookback: int = 252,
                 cost: float = COST):
        self.name, self.mu, self.sigma, self.lookback, self.cost = name, mu, sigma, lookback, cost

    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: MarketContext) -> pd.Series:
        import cvxpy as cp
        from pypfopt import EfficientFrontier, expected_returns
        tickers = list(pred.index)
        hist = ctx.close[tickers].iloc[-self.lookback:].dropna(axis=1)
        tickers = list(hist.columns)
        # forecast vols: keep Ledoit-Wolf correlations, use the risk model's volatilities
        cov = forecast_covariance(hist, pred["sigma_hat"] if self.sigma == "forecast" else None, self.lookback)
        if self.mu == "historical":
            mu = expected_returns.mean_historical_return(hist, compounding=False, frequency=HORIZON)
        else:
            mu = pred.loc[tickers, "r_hat"].astype(float)
        mu["CASH"] = ctx.cash_ret
        cov = cov.reindex(index=mu.index, columns=mu.index).fillna(0.0)
        cov.loc["CASH", "CASH"] = 1e-10
        bounds = [(0.0, 0.0) if is_excluded(t, goal) else (0.0, goal.max_weight) for t in tickers] + [(0.0, 1.0)]
        prev = current.reindex(tickers).fillna(0.0).to_numpy()
        try:
            ef = EfficientFrontier(mu, cov, weight_bounds=bounds, solver="CLARABEL")
            ef.add_objective(lambda w: self.cost * cp.norm1(w[:-1] - prev))   # stocks only; cash is free
            ef.max_quadratic_utility(risk_aversion=goal.risk_aversion)
            return as_weights(ef.clean_weights(cutoff=1e-4))   # drop solver noise (e.g. 1e-8 on excluded stocks)
        except Exception as e:  # solver failure: keep the current portfolio this week
            log.warning("[MV] solver failed (%s); keeping current weights", type(e).__name__)
            return current
