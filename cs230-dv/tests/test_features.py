"""Leakage and split checks: the properties every reported number depends on."""
import numpy as np
import pandas as pd
import pytest

from portfolio_ranker.config import HORIZON, SPLITS, TRAIN_DEV_FRACTION
from portfolio_ranker.data.features import (
    MARKET_FEATURES,
    RISK_FEATURES,
    TAB_FEATURES,
    build_dataset,
    cash_rate,
    cross_sectional_rank,
    normalize,
)


def test_splits_are_ordered_and_disjoint(dataset):
    rows, _ = dataset
    order = ["pretrain", "train", "dev", "val", "test"]
    spans = {s: (rows.loc[rows.split == s, "date"].min(), rows.loc[rows.split == s, "date"].max()) for s in order}
    for a, b in zip(order, order[1:], strict=False):
        assert spans[a][1] < spans[b][0], f"{a} overlaps {b}"
    for s in order:
        lo, hi = (pd.Timestamp(x) for x in SPLITS[s])
        assert lo <= spans[s][0] and spans[s][1] <= hi


def test_train_dev_is_random_tenth_of_training_weeks(dataset):
    rows, _ = dataset
    td = rows.loc[rows.split == "train_dev", "date"].unique()
    tr = rows.loc[rows.split == "train", "date"].unique()
    lo, hi = (pd.Timestamp(x) for x in SPLITS["train"])
    assert ((td >= lo) & (td <= hi)).all()
    assert not set(td) & set(tr)
    assert len(td) / (len(td) + len(tr)) == pytest.approx(TRAIN_DEV_FRACTION, abs=0.01)
    assert np.diff(np.sort(td)).max() > np.timedelta64(60, "D"), "train-dev weeks should be scattered, not a block"


def test_label_windows_end_inside_their_split(market, dataset):
    close, _, _ = market
    rows, _ = dataset
    days = close.index
    for s in ["train", "dev", "val", "test"]:
        last = rows.loc[rows.split == s, "date"].max()
        label_end = days[days.get_loc(last) + HORIZON]
        assert label_end <= pd.Timestamp(SPLITS[s][1])


def test_features_do_not_look_ahead(market, dataset):
    """Changing prices after a cutoff must not change any feature on or before it."""
    close, volume, fred = market
    rows, _ = dataset
    cutoff = pd.Timestamp("2015-06-30")
    shocked = close.copy()
    rng = np.random.default_rng(1)
    shocked.loc[shocked.index > cutoff] *= rng.uniform(0.5, 1.5, size=shocked.loc[shocked.index > cutoff].shape)
    rows2, _ = build_dataset(shocked, volume, fred)
    cols = TAB_FEATURES + RISK_FEATURES + MARKET_FEATURES
    a = rows[rows.date <= cutoff].set_index(["date", "ticker"])[cols]
    b = rows2[rows2.date <= cutoff].set_index(["date", "ticker"])[cols]
    a, b = a.align(b, join="inner")
    assert len(a) > 1000
    pd.testing.assert_frame_equal(a, b)


def test_alpha_is_demeaned_within_each_week(dataset):
    rows, _ = dataset
    assert rows.groupby("date")["fwd_alpha"].mean().abs().max() < 1e-12


def test_cross_sectional_rank_range(dataset):
    rows, _ = dataset
    cs = cross_sectional_rank(rows, TAB_FEATURES)
    vals = cs[[f"{c}_cs" for c in TAB_FEATURES]]
    assert vals.min().min() >= -0.5 and vals.max().max() <= 0.5
    assert cs.groupby("date")["mom5_cs"].mean().abs().max() < 1e-9


def test_normalization_uses_training_statistics_only(dataset):
    rows, _ = dataset
    z = normalize(rows, ["vix"])
    shifted = rows.copy()
    shifted.loc[shifted.split != "train", "vix"] += 100.0     # change only non-training data
    z2 = normalize(shifted, ["vix"])
    train = rows.split == "train"
    pd.testing.assert_series_equal(z.loc[train, "vix_z"], z2.loc[train, "vix_z"])


def test_cash_rate_is_lagged_one_day(market):
    close, _, fred = market
    r = cash_rate(fred, close.index)
    d = close.index[100]
    prev = close.index[99]
    assert r[d] == pytest.approx(fred.loc[prev, "fedfunds"] / 100 / 252)
