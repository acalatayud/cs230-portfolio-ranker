"""Paired comparisons: CE tables and 4-week block-bootstrap intervals for strategy differences."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from ..config import MAIN_BASELINE, OURS
from ..goals import Goal
from ..model.forecasters import ZERO

if TYPE_CHECKING:
    from .forecasts import ReturnResult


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


@dataclass
class Comparison:
    ce: pd.DataFrame          # CE (%/yr), strategy x goal
    deltas: pd.DataFrame      # vs. the main baseline, 95% intervals
    summary: pd.DataFrame
    reference: str | None
    vs_ours: pd.DataFrame | None = None   # certified ranker minus every other strategy, 95% intervals
    weekly: pd.DataFrame | None = None    # weekly records of every strategy and goal


def compare(per_goal: pd.DataFrame, weekly: pd.DataFrame, returns: ReturnResult, goals: list[Goal],
            eval_split: str, reference: str = MAIN_BASELINE, ours: str = OURS) -> Comparison:
    """CE per strategy and investor, each strategy against the reference and ours against each strategy."""
    order = list(dict.fromkeys(per_goal["strategy"]))
    goal_names = [g.name for g in goals]
    ce = (100 * per_goal.pivot(index="strategy", columns="goal", values="CE_return")).reindex(index=order,
                                                                                              columns=goal_names)
    ref = reference if reference in order else None

    def paired(a, b):
        """CE of strategy a minus strategy b per goal, paired 4-week block bootstrap."""
        rows = []
        for g in goal_names:
            ua = weekly[(weekly["strategy"] == a) & (weekly["goal"] == g)].sort_values("date")["U"]
            ub = weekly[(weekly["strategy"] == b) & (weekly["goal"] == g)].sort_values("date")["U"]
            d, lo, hi = block_bootstrap_diff(ua.to_numpy(), ub.to_numpy())
            rows.append({"goal": g, "dCE_pct": 100 * d, "lo95_pct": 100 * lo, "hi95_pct": 100 * hi,
                         "significant": lo > 0 or hi < 0})
        return rows

    deltas = [{"strategy": s, **r} for s in order for r in paired(s, ref)] if ref else []
    vs_ours = ([{"other": s, **r} for s in order if s != ours for r in paired(ours, s)]
               if ours in order else [])
    summary = (per_goal.groupby(["strategy", "forecaster", "goal_aware"], sort=False)
               [["CE_return", "ann_return", "ann_vol", "sharpe", "max_drawdown", "turnover", "invested",
                 "violation_rate"]].mean().reset_index())
    by_fc = returns.table.set_index("forecaster")
    summary.insert(3, "forecast_rank_IC", summary["forecaster"].map(by_fc[f"{eval_split}_rank_IC"]))
    summary.loc[summary["forecaster"] == ZERO, "forecast_rank_IC"] = np.nan
    return Comparison(ce, pd.DataFrame(deltas), summary, ref, pd.DataFrame(vs_ours) if vs_ours else None,
                      weekly.drop(columns=["held"], errors="ignore"))
