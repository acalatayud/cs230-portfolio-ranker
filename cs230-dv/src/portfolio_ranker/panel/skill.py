"""Skill gate for a learned return forecast: guarantee C3.

A weekly return forecast is weak and unstable (rank IC around 0.01, negative in some years), and using it without
skill costs turnover. The gate lets a strategy tilt toward the forecast only while a sequential test has enough
evidence that the forecast ranks stocks better than chance.

  x_v   realized rank IC of the forecast in week v (Spearman correlation with the week's returns), in [-1, 1]
  M_w   = prod over finished weeks v < w of (1 + lambda_v * x_v), the wealth of a bettor who stakes a share
          lambda_v in [0, CAP] on "the forecast has skill"; lambda_v depends on earlier weeks only
  open  at decision w iff M_w >= 1 / level
  size  while open, the forecast is scaled by the mean IC of all finished weeks, shrunk toward 0 by PRIOR_WEEKS
        weeks of zero IC and clipped to [0, max_ic]

C3. If the forecast has no skill, i.e. E[x_v | weeks before v] <= 0 for every week, then M is a non-negative
supermartingale starting at 1, and by Ville's inequality P(the gate is open in any week, ever) <= level. The bound
holds for any dependence between weeks and with no distribution assumption, because the rank IC is bounded. It
says nothing about how fast a forecast with real skill is admitted; with a weekly IC of 0.02 and a standard
deviation of 0.1 that takes years. Everything at decision w uses weeks that ended by w (tests/test_panel.py).

The construction is the test martingale of "testing by betting" (Shafer 2021; Waudby-Smith and Ramdas 2024) with
a plug-in bet lambda = mean / (variance + mean^2) of the earlier weeks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import Panel

LEVEL = 0.10            # chance that a forecast without skill is ever used
CAP = 0.75              # largest stake: 1 + lambda * x >= 0.25 > 0 for x >= -1
PRIOR_WEEKS = 52        # shrinkage of the IC estimate toward 0
BET_PRIOR_WEEKS = 26    # the stake's mean / variance estimates start from this many weeks of (0, BET_PRIOR_SD)
BET_PRIOR_SD = 0.10
MAX_IC = 0.10


def weekly_ic(P: Panel, key: str) -> np.ndarray:
    """(W,) rank IC of P.extra[key] against each week's holding-period return; NaN without a full forecast."""
    out = np.full(P.n_weeks, np.nan)
    for v in range(P.n_weeks):
        a = P.extra[key][v, P.univ[v]]
        if not np.isfinite(a).all() or P.hold_len(v) < 1:
            continue
        r, _ = P.fwd(v)
        ic = spearmanr(a, np.log1p(np.clip(r, -0.95, None)).sum(0)).statistic
        out[v] = ic if np.isfinite(ic) else np.nan
    return out


def log_wealth(x: np.ndarray, cap: float = CAP, prior_weeks: int = BET_PRIOR_WEEKS,
               prior_sd: float = BET_PRIOR_SD) -> np.ndarray:
    """log M after each week of the IC series x (NaN: no bet that week). The stake for week v is set from the
    weeks before v."""
    out = np.zeros(len(x))
    n, total, ss, cur = 0, 0.0, prior_weeks * prior_sd ** 2, 0.0
    for i, xi in enumerate(x):
        if np.isfinite(xi):
            mean, var = total / (n + prior_weeks), ss / (n + prior_weeks)
            lam = float(np.clip(mean / (var + mean ** 2), 0.0, cap))
            cur += np.log1p(lam * float(np.clip(xi, -1.0, 1.0)))
            ss += (xi - mean) ** 2
            total += xi
            n += 1
        out[i] = cur
    return out


class SkillGate:
    """Point-in-time gate and scale for the return forecast P.extra[key]."""

    def __init__(self, P: Panel, key: str, level: float = LEVEL, prior_weeks: int = PRIOR_WEEKS,
                 max_ic: float = MAX_IC):
        self.key, self.level = key, level
        self.dates = P.days[P.dec_idx]
        self.x = weekly_ic(P, key)
        lw = log_wealth(self.x)
        seen = np.isfinite(self.x)
        mean = np.cumsum(np.where(seen, self.x, 0.0)) / (np.cumsum(seen) + prior_weeks)
        # week v's holding period ends by the decision of week v + 1: shift everything by one week
        self.log_wealth = np.concatenate([[0.0], lw[:-1]])
        self.ic = np.clip(np.concatenate([[0.0], mean[:-1]]), 0.0, max_ic)
        self.open = self.log_wealth >= np.log(1.0 / level)

    def weight(self, w: int) -> float:
        """IC used to scale the forecast at decision w (0 while the gate is closed)."""
        return float(self.ic[w]) if self.open[w] else 0.0

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(dict(date=self.dates, realized_ic=self.x, log_wealth=self.log_wealth,
                                 threshold=np.log(1.0 / self.level), open=self.open,
                                 weight=np.where(self.open, self.ic, 0.0)))
