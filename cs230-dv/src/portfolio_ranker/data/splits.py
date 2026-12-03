"""Chronological train / dev / val / test splits with a purge gap, plus the CS230 train-dev set."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import HORIZON, SEED, SPLITS, TRAIN_DEV_FRACTION


def assign_splits(dates: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Split label per row. train/dev/val/test are chronological and drop weeks whose
    label window crosses a split end (purge gap). A random TRAIN_DEV_FRACTION of the
    training weeks becomes 'train_dev' (CS230 train-dev set, diagnostics only)."""
    pos = pd.Series(np.arange(len(trading_days)), index=trading_days)
    out = pd.Series(pd.NA, index=dates.index, dtype="object")
    for name, (start, end) in SPLITS.items():
        last = pos[trading_days[trading_days <= pd.Timestamp(end)][-1]]
        ok = (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end)) & (dates.map(pos) + HORIZON <= last)
        out[ok] = name
    train_weeks = np.array(sorted(dates[out == "train"].unique()))
    rng = np.random.default_rng(SEED)
    held = rng.choice(train_weeks, size=int(round(TRAIN_DEV_FRACTION * len(train_weeks))), replace=False)
    out[dates.isin(held)] = "train_dev"
    return out
