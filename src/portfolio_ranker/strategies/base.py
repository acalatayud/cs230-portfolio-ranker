"""The strategy interface. Every portfolio rule (baselines, rankers, published methods) implements Strategy,
so the backtest treats them identically."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import pandas as pd

from ..goals import Goal


@dataclass(frozen=True)
class MarketContext:
    """What a strategy may know at a decision date, besides the forecasts.
    close: prices up to and including the decision date; cash_ret: this week's cash return (known in advance);
    drawdown: the investor's current loss from the portfolio's peak."""
    close: pd.DataFrame
    cash_ret: float
    drawdown: float = 0.0


@runtime_checkable
class Strategy(Protocol):
    """weights(pred, current, goal, ctx) -> target weights (incl. "CASH"), summing to at most 1.

    pred    : DataFrame indexed by ticker for one decision date, with the features and
              score (forecast z-scored within the week), r_hat (expected weekly return),
              sigma_hat (weekly volatility forecast), sector, tags
    current : current weights (after last week's price moves)
    goal_aware: False means everyone gets the same portfolio (simulated once, rescored per investor).
    """
    name: str
    goal_aware: bool

    def weights(self, pred: pd.DataFrame, current: pd.Series, goal: Goal, ctx: MarketContext) -> pd.Series: ...


def as_weights(d: dict | pd.Series) -> pd.Series:
    """Weights as a Series without (near-)zero entries."""
    s = pd.Series(d, dtype=float)
    return s[s > 1e-6]
