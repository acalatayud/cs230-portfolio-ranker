"""Evaluation: forecast metrics (return and risk models), portfolio metrics per goal,
and paired block-bootstrap intervals.

Portfolio metrics per goal:
  * CE_return : 52 * mean(U), the annualized certainty-equivalent return (optimizing metric)
  * violation : share of weeks breaking the goal (satisficing metric): holding an excluded
                stock, being beyond the loss limit, or a stricter goal taking clearly more
                ex-ante risk than a looser one (tolerance RISK_TOL)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .goals import more_cautious
from .models.returns import TARGET

RISK_TOL = 1e-4   # weekly volatility units (0.01%); smaller gaps are solver noise, not inconsistency


def _weekly_ic(dates, a, b):
    df = pd.DataFrame({"d": np.asarray(dates), "a": a, "b": b})
    ics = np.array([spearmanr(g["a"], g["b"]).statistic for _, g in df.groupby("d") if g["a"].std() > 0])
    if len(ics) == 0:
        return np.nan, np.nan
    return float(ics.mean()), float(ics.mean() / (ics.std() + 1e-12) * np.sqrt(len(ics)))


def forecast_metrics(rows, pred):
    """Out-of-sample R^2 of alpha vs. the zero forecast, mean weekly rank
    correlation across stocks (IC) and its t-statistic, and how often the sign
    of alpha is right."""
    y = rows[TARGET].to_numpy()
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum(y ** 2)
    ic, ic_t = _weekly_ic(rows["date"], pred, y)
    hit = np.mean(np.sign(pred) == np.sign(y)) if np.any(pred != 0) else np.nan
    return {"R2_oos": r2, "rank_IC": ic, "IC_t": ic_t, "hit_rate": hit}


def risk_metrics(rows, sigma):
    """Rank IC between forecast and realized volatility, QLIKE loss (lower is
    better; the standard loss for comparing variance forecasts), and the ratio
    realized / forecast volatility (1 = unbiased)."""
    rv = rows["fwd_rv"].clip(lower=1e-8).to_numpy()
    s2 = np.asarray(sigma) ** 2
    ic, _ = _weekly_ic(rows["date"], sigma, np.sqrt(rv))
    q = rv / s2
    return {"vol_rank_IC": ic, "QLIKE": float(np.mean(q - np.log(q) - 1)),
            "realized_over_forecast": float(np.sqrt(rv.mean() / s2.mean()))}


def metrics(weekly, goals):
    g_by_name = {g.name: g for g in goals}
    df = weekly.copy()
    df["loss_breach"] = [dd > g_by_name[n].max_drawdown for dd, n in zip(df["drawdown"], df["goal"], strict=True)]

    # consistency: an investor never takes more predicted risk than a less cautious one (goals.more_cautious)
    df["inconsistent"] = False
    risk = df.pivot(index="date", columns="goal", values="ex_ante_risk")
    for a in goals:
        for b in goals:
            if more_cautious(a, b) and a.name in risk and b.name in risk:
                bad = risk[a.name] > risk[b.name] + RISK_TOL
                df.loc[(df["goal"] == a.name) & df["date"].isin(bad[bad].index), "inconsistent"] = True
    # weekly loss beyond the investor's stated limit (before trading costs)
    df["limit_breach"] = [(r + c) < -g_by_name[n].weekly_loss_limit for r, c, n in
                          zip(df["ret"], df["cost"], df["goal"], strict=True)]
    df["violation"] = df["excluded_held"] | df["loss_breach"] | df["inconsistent"]

    rows = []
    for name, g in df.groupby("goal", sort=False):
        r, excess = g["ret"], g["ret"] - g["cash_ret"]
        wealth = (1 + r).cumprod()
        rows.append({
            "goal": name,
            "CE_return": 52 * g["U"].mean(),
            "ann_return": 52 * r.mean(),
            "ann_vol": np.sqrt(52) * r.std(),
            "sharpe": np.sqrt(52) * excess.mean() / excess.std() if excess.std() > 0 else np.nan,
            "max_drawdown": float((1 - wealth / wealth.cummax()).max()),
            "turnover": g["turnover"].mean(),
            "invested": g["invested"].mean(),
            "excluded_rate": g["excluded_held"].mean(),
            "loss_breach_rate": g["loss_breach"].mean(),
            "inconsistent_rate": g["inconsistent"].mean(),
            "violation_rate": g["violation"].mean(),
            "weekly_limit_breach_rate": g["limit_breach"].mean(),
        })
    return pd.DataFrame(rows)


def block_bootstrap_diff(u_a, u_b, block=4, reps=2000, seed=0):
    """Paired moving-block bootstrap of 52 * mean(u_a - u_b) (weekly utilities of two strategies
    on the same weeks). Blocks of 4 weeks keep short-run dependence. Returns (diff, lo95, hi95)."""
    d = np.asarray(u_a) - np.asarray(u_b)
    n = len(d)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    m = 52 * d[idx].mean(1)
    return 52 * d.mean(), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))
