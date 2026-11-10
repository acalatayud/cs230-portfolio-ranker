"""Week-by-week simulation and metrics, with the milestone's investor score.

For each goal and decision date: the strategy picks weights, we pay COST per unit
of turnover, then hold the portfolio for HORIZON trading days with positions
drifting (buy-and-hold within the week; cash earns the daily federal funds rate).
The week's score for an investor with risk aversion gamma is

    U = sum_d R_d - gamma/2 * sum_d R_d^2 - COST * sum_i |w_i - h_i|

(R_d: daily portfolio returns), as in the milestone and the ranker repo's
src/common.py. The metrics computed from the weekly records are in evaluation.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COST, HORIZON
from .goals import is_excluded


def hold_week(x, r, rf):
    """Buy-and-hold for one week. x: (n,) asset weights (rest in cash), r: (H, n) daily
    simple returns, rf: (H,) daily cash returns. Returns daily portfolio returns (H,) and end weights."""
    v = x[None, :] * np.cumprod(1 + r, axis=0)
    cash = (1 - x.sum()) * np.cumprod(1 + rf)
    tot = v.sum(1) + cash
    R = tot / np.concatenate([[1.0], tot[:-1]]) - 1
    return R, v[-1] / tot[-1]


def simulate(strategy, eval_rows, close, rf, goals):
    """rf: daily cash return indexed like close (features.cash_rate)."""
    close = close.sort_index().ffill(limit=5)
    rets = close.pct_change()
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
            ctx = {"close": close.iloc[:p + 1], "cash_ret": float(pred["cash_ret"].iloc[0])}
            new = strategy.weights(pred, w, goal, ctx)
            new = new / new.sum()
            assets = sorted((set(new.index) | set(w.index)) - {"CASH"})
            turnover = float(sum(abs(new.get(t, 0.0) - w.get(t, 0.0)) for t in assets))
            held = [t for t in new.index if t != "CASH"]
            r = rets.iloc[p + 1:p + 1 + HORIZON][held].fillna(0.0).to_numpy()
            rfw = rf.iloc[p + 1:p + 1 + HORIZON].to_numpy()
            R, end = hold_week(new[held].to_numpy(float), r, rfw)
            tc = COST * turnover
            Rw = float(np.prod(1 + R) - 1 - tc)
            wealth *= 1 + Rw
            peak = max(peak, wealth)
            sig = {t: pred.at[t, "sigma_hat"] if t in pred.index else vol20.at[d, t] for t in held}
            goal_records.append({
                "goal": goal.name, "date": d, "ret": Rw, "sum_R": float(R.sum()), "sum_R2": float((R ** 2).sum()),
                "cost": tc, "U": float(R.sum() - goal.risk_aversion / 2 * (R ** 2).sum() - tc),
                "turnover": turnover, "cash_ret": float(np.prod(1 + rfw) - 1),
                "invested": float(new[held].sum()), "drawdown": 1 - wealth / peak,
                "ex_ante_risk": float(sum(new[t] * sig[t] for t in held)),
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
    r["U"] = rec["sum_R"] - goal.risk_aversion / 2 * rec["sum_R2"] - rec["cost"]
    r["excluded_held"] = any(is_excluded(t, goal) for t in rec["held"])
    return r
