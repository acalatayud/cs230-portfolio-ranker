"""Weekly simulation: trade at the decision date (COST per unit of turnover), then hold with drifting
positions until the next decision date (HORIZON days, 4 in holiday weeks). Weekly score
    U = sum_d R_d - gamma/2 sum_d R_d^2 - kappa sum_d max(-R_d, 0) - COST * turnover.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..config import COST, HORIZON
from ..covariance import full_covariance
from ..data.features import holding_days, holding_window
from ..goals import Goal, is_excluded
from ..model.forecasters import ZERO, cs_zscore, expected_returns
from ..strategies.base import MarketContext, Strategy
from .metrics import metrics

if TYPE_CHECKING:
    from ..data.dataset import Dataset
    from .forecasts import ReturnResult, RiskResult

log = logging.getLogger(__name__)


def utility(goal: Goal, R: np.ndarray, cost: float) -> float:
    """The investor score U of one week (R: daily portfolio returns, cost: trading cost paid)."""
    return float(R.sum() - goal.risk_aversion / 2 * (R ** 2).sum()
                 - goal.loss_aversion * np.maximum(-R, 0.0).sum() - cost)


def ex_ante_risk(weights: pd.Series, cov: tuple[list[str], np.ndarray] | None, vol: pd.Series) -> float:
    """Forecast portfolio volatility sqrt(w' Sigma w) over the stocks in cov, plus a
    linear term w * vol for other assets (SPY)."""
    held = weights.drop("CASH", errors="ignore")
    if cov is None:
        return float((held * vol.reindex(held.index).fillna(0.0)).sum())
    tickers, S = cov
    w = held.reindex(tickers).fillna(0.0).to_numpy()
    other = held.drop([t for t in held.index if t in tickers])
    return float(np.sqrt(max(w @ S @ w, 0.0)) + (other * vol.reindex(other.index).fillna(0.0)).sum())


def covariances(eval_rows: pd.DataFrame, close: pd.DataFrame) -> dict:
    """Forecast covariance (from sigma_hat) of the stocks on every decision date."""
    close = close.sort_index().ffill(limit=5)
    out = {}
    for d, g in eval_rows.groupby("date"):
        tickers = sorted(g["ticker"])
        out[d] = (tickers, full_covariance(close.loc[:d], g.set_index("ticker")["sigma_hat"], tickers))
    return out


def hold_week(x, r, rf):
    """Buy-and-hold for one week. x: (n,) asset weights (rest in cash), r: (H, n) daily
    simple returns, rf: (H,) daily cash returns. Returns daily portfolio returns (H,) and end weights."""
    v = x[None, :] * np.cumprod(1 + r, axis=0)
    cash = (1 - x.sum()) * np.cumprod(1 + rf)
    tot = v.sum(1) + cash
    R = tot / np.concatenate([[1.0], tot[:-1]]) - 1
    return R, v[-1] / tot[-1]


def simulate(strategy: Strategy, eval_rows: pd.DataFrame, close: pd.DataFrame, rf: pd.Series, goals: list[Goal],
             covs: dict | None = None) -> pd.DataFrame:
    """rf: daily cash return indexed like close (features.cash_rate); covs: covariances(eval_rows, close),
    passed in so that several strategies can share it."""
    covs = covs if covs is not None else covariances(eval_rows, close)
    close = close.sort_index().ffill(limit=5)
    rets = close.pct_change()
    hdays = holding_days(close.index)
    vol20 = rets.rolling(20).std() * np.sqrt(HORIZON)   # ex-ante risk for assets without sigma_hat (SPY)
    pos = pd.Series(np.arange(len(close)), index=close.index)
    rf = rf.reindex(close.index).fillna(0.0)
    dates = sorted(eval_rows["date"].unique())
    by_date = {d: g.set_index("ticker") for d, g in eval_rows.groupby("date")}
    records, shared = [], None   # goal-blind strategies give everyone the same portfolio
    for goal in goals:
        if not strategy.goal_aware and shared is not None:
            records += [_rescore(r, goal) for r in shared]
            continue
        w = pd.Series({"CASH": 1.0})
        wealth = peak = 1.0
        goal_records = []
        for d in dates:
            pred, p = by_date[d], pos[d]
            ctx = MarketContext(close=close.iloc[:p + 1], cash_ret=float(pred["cash_ret"].iloc[0]),
                                drawdown=1 - wealth / peak)
            new = strategy.weights(pred, w, goal, ctx)
            new = new / new.sum()
            assets = sorted((set(new.index) | set(w.index)) - {"CASH"})
            turnover = float(sum(abs(new.get(t, 0.0) - w.get(t, 0.0)) for t in assets))
            held = [t for t in new.index if t != "CASH"]
            n = holding_window(hdays, d)                    # until the next decision date
            r = rets.iloc[p + 1:p + 1 + n][held].fillna(0.0).to_numpy()
            rfw = rf.iloc[p + 1:p + 1 + n].to_numpy()
            R, end = hold_week(new[held].to_numpy(float), r, rfw)
            tc = COST * turnover
            Rw = float(np.prod(1 + R) - 1 - tc)
            wealth *= 1 + Rw
            peak = max(peak, wealth)
            goal_records.append({
                "goal": goal.name, "date": d, "ret": Rw, "sum_R": float(R.sum()), "sum_R2": float((R ** 2).sum()),
                "sum_loss": float(np.maximum(-R, 0.0).sum()), "cost": tc, "U": utility(goal, R, tc),
                "turnover": turnover, "cash_ret": float(np.prod(1 + rfw) - 1),
                "invested": float(new[held].sum()), "drawdown": 1 - wealth / peak,
                "ex_ante_risk": ex_ante_risk(new, covs.get(d), vol20.loc[d]),
                "excluded_held": any(is_excluded(t, goal) for t in held), "held": tuple(held),
            })
            w = pd.Series(end, index=held)
            w["CASH"] = max(1.0 - end.sum(), 0.0)
        records += goal_records
        if not strategy.goal_aware:
            shared = goal_records
    return pd.DataFrame(records)


def _rescore(rec, goal):
    """Same weekly returns, scored for another investor (goal-blind strategies)."""
    r = dict(rec, goal=goal.name)
    r["U"] = (rec["sum_R"] - goal.risk_aversion / 2 * rec["sum_R2"] - goal.loss_aversion * rec["sum_loss"]
              - rec["cost"])
    r["excluded_held"] = any(is_excluded(t, goal) for t in rec["held"])
    return r


def eval_rows(ds: Dataset, returns: ReturnResult, risk: RiskResult, name: str) -> pd.DataFrame:
    """Evaluation rows with score, sigma_hat and r_hat from forecaster `name`."""
    r = ds.ev.copy()
    r["score"] = cs_zscore(r["date"], returns.preds[name])
    r["sigma_hat"] = risk.sigma_eval
    r["r_hat"] = expected_returns(r["score"], r["sigma_hat"], returns.dev_ic[name], ds.mu_market)
    return r


def run_backtests(runs: list[tuple[Strategy, str]], ds: Dataset, returns: ReturnResult, risk: RiskResult,
                  close: pd.DataFrame, rf: pd.Series, goals: list[Goal]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per_goal metrics, weekly records) for every strategy."""
    per_goal, weekly_all = [], []
    covs = covariances(eval_rows(ds, returns, risk, ZERO), close)
    for strat, fc_name in runs:
        log.info("[backtest] %s", strat.name)
        weekly = simulate(strat, eval_rows(ds, returns, risk, fc_name), close, rf, goals, covs)
        m = metrics(weekly, goals)
        m.insert(0, "strategy", strat.name)
        m.insert(1, "forecaster", fc_name)
        m.insert(2, "goal_aware", strat.goal_aware)
        per_goal.append(m)
        weekly_all.append(weekly.assign(strategy=strat.name))
    return pd.concat(per_goal, ignore_index=True), pd.concat(weekly_all, ignore_index=True)
