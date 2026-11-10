"""Baseline strategies. Every strategy implements

    weights(pred, current, goal, ctx) -> pd.Series of weights (incl. "CASH")

  pred    : DataFrame indexed by ticker for one decision date, with columns
            score (forecast z-scored within the week, for ranking),
            r_hat (expected weekly return), sigma_hat (weekly volatility forecast), sector, tags
  current : current weights (after last week's price moves)
  goal    : goals.Goal
  ctx     : dict with 'close' (prices up to the decision date) and 'cash_ret' (this week's cash return)

Your goal-conditioned ranker should implement the same method, so it can be
dropped into backtest.py and compared on exactly the same footing.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import COST, HORIZON, N_DROP, TOP_K
from .goals import is_excluded

log = logging.getLogger(__name__)


def _series(d):
    s = pd.Series(d, dtype=float)
    return s[s > 1e-6]


class AllCash:
    name, goal_aware = "All cash", False
    def weights(self, pred, current, goal, ctx):
        return _series({"CASH": 1.0})


class BuyAndHold:
    """Equal weight in every stock once, then never trade (goal-blind)."""
    name, goal_aware = "Buy-and-hold (equal weight)", False
    def weights(self, pred, current, goal, ctx):
        if current.drop("CASH", errors="ignore").sum() > 0:
            return current
        return _series({t: 1 / len(pred) for t in pred.index})


class TopKDropout:
    """Qlib-style top-k strategy (goal-blind): hold the TOP_K stocks with the
    highest forecast, replacing at most N_DROP holdings per week."""
    goal_aware = False
    def __init__(self, forecaster_name):
        self.name = f"Top-{TOP_K} dropout + {forecaster_name}"
    def weights(self, pred, current, goal, ctx):
        ranked = pred["score"].sort_values(ascending=False)
        held = [t for t in current.index if t != "CASH" and t in ranked.index]
        if not held:
            keep = list(ranked.index[:TOP_K])
        else:
            held = sorted(held, key=lambda t: ranked[t], reverse=True)
            keep = held[:max(len(held) - N_DROP, 0)]
            for t in ranked.index:
                if len(keep) >= TOP_K:
                    break
                if t not in keep:
                    keep.append(t)
        return _series({t: 1 / len(keep) for t in keep})


class SpyCash:
    """Goal-aware index baseline (milestone): SPY + cash, rebalanced weekly to the equity share
    min(1, ratio / gamma), where ratio = mean weekly SPY excess return / mean weekly sum of squared
    daily returns over the training years (the share that maximizes the investor score)."""
    name, goal_aware = "SPY + cash", True
    def __init__(self, ratio, ticker="SPY"):
        self.ratio, self.ticker = ratio, ticker
    def weights(self, pred, current, goal, ctx):
        share = min(1.0, max(self.ratio / goal.risk_aversion, 0.0))
        return _series({self.ticker: share, "CASH": 1.0 - share})


class RuleBasedRanker:
    """Goal-aware hand-made rule: score every allowed stock by
    r_hat - lambda/2 * sigma_hat^2 - cost of buying it (0 if already held), and hold the
    best ones that beat cash, at most 1/max_weight of them, each at max_weight; the rest in cash.
    This is the simple rule a learned ranker has to beat."""
    goal_aware = True
    def __init__(self, forecaster_name):
        self.name = f"Rule-based ranker + {forecaster_name}"
    def weights(self, pred, current, goal, ctx):
        allowed = pred[[not is_excluded(t, goal) for t in pred.index]]
        held = current.drop("CASH", errors="ignore")
        held = set(held[held > 1e-6].index)
        buy_cost = np.array([0.0 if t in held else 2 * COST for t in allowed.index])   # buy now, sell later
        score = allowed["r_hat"] - goal.risk_aversion / 2 * allowed["sigma_hat"] ** 2 - buy_cost
        n = int(round(1 / goal.max_weight))
        best = score[score > ctx["cash_ret"]].nlargest(n).index
        w = {t: goal.max_weight for t in best}
        w["CASH"] = 1.0 - goal.max_weight * len(best)
        return _series(w)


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
    def __init__(self, name, mu="forecast", sigma="forecast", lookback=252):
        self.name, self.mu, self.sigma, self.lookback = name, mu, sigma, lookback
    def weights(self, pred, current, goal, ctx):
        import cvxpy as cp
        from pypfopt import EfficientFrontier, expected_returns, risk_models
        tickers = list(pred.index)
        hist = ctx["close"][tickers].iloc[-self.lookback:].dropna(axis=1)
        tickers = list(hist.columns)
        cov = risk_models.CovarianceShrinkage(hist, frequency=HORIZON).ledoit_wolf()
        if self.sigma == "forecast":
            sd = np.sqrt(np.diag(cov))
            sig = pred.loc[tickers, "sigma_hat"].to_numpy(float)
            cov = cov * np.outer(sig / sd, sig / sd)            # keep correlations, use forecast volatilities
        if self.mu == "historical":
            mu = expected_returns.mean_historical_return(hist, compounding=False, frequency=HORIZON)
        else:
            mu = pred.loc[tickers, "r_hat"].astype(float)
        mu["CASH"] = ctx["cash_ret"]
        cov = cov.reindex(index=mu.index, columns=mu.index).fillna(0.0)
        cov.loc["CASH", "CASH"] = 1e-10
        bounds = [(0.0, 0.0) if is_excluded(t, goal) else (0.0, goal.max_weight) for t in tickers] + [(0.0, 1.0)]
        prev = current.reindex(tickers).fillna(0.0).to_numpy()
        try:
            ef = EfficientFrontier(mu, cov, weight_bounds=bounds, solver="CLARABEL")
            ef.add_objective(lambda w: COST * cp.norm1(w[:-1] - prev))   # stocks only; cash is free
            ef.max_quadratic_utility(risk_aversion=goal.risk_aversion)
            return _series(ef.clean_weights(cutoff=1e-4))   # drop solver noise (e.g. 1e-8 on excluded stocks)
        except Exception as e:  # solver failure: keep the current portfolio this week
            log.warning("[MV] solver failed (%s); keeping current weights", type(e).__name__)
            return current
