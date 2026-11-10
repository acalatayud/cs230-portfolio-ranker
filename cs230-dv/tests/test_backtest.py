"""The investor score and the weekly simulation."""
import numpy as np
import pandas as pd
import pytest

from cs230_baselines.backtest import hold_week, simulate
from cs230_baselines.goals import Goal
from cs230_baselines.strategies import AllCash, BuyAndHold


def test_all_cash_earns_the_cash_rate():
    rf = np.full(5, 0.0002)
    R, end = hold_week(np.zeros(3), np.random.default_rng(0).normal(0, 0.01, (5, 3)), rf)
    np.testing.assert_allclose(R, rf)
    np.testing.assert_allclose(end, 0.0)


def test_positions_drift_with_prices():
    r = np.array([[0.10], [0.0], [0.0], [0.0], [0.0]])
    R, end = hold_week(np.array([0.5]), r, np.zeros(5))
    assert R[0] == pytest.approx(0.05)
    assert end[0] == pytest.approx(0.55 / 1.05)


@pytest.fixture(scope="module")
def eval_rows(dataset):
    rows, _ = dataset
    ev = rows[rows.split == "val"].copy()
    ev["sigma_hat"], ev["score"], ev["r_hat"] = ev["vol20"], 0.0, 0.001
    return ev


@pytest.fixture(scope="module")
def rf(market):
    from cs230_baselines.features import cash_rate
    close, _, fred = market
    return cash_rate(fred, close.index)


GOALS = [Goal("low", risk_aversion=3.0, max_drawdown=0.3, strictness=1),
         Goal("high", risk_aversion=35.0, max_drawdown=0.1, strictness=2)]


def test_all_cash_score_matches_formula(market, eval_rows, rf):
    close, _, _ = market
    wk = simulate(AllCash(), eval_rows, close, rf, GOALS)
    assert (wk["turnover"] == 0).all()
    for g in GOALS:
        w = wk[wk.goal == g.name]
        np.testing.assert_allclose(w["U"], w["sum_R"] - g.risk_aversion / 2 * w["sum_R2"])
        np.testing.assert_allclose(1 + w["ret"], 1 + w["cash_ret"])


def test_goal_blind_strategy_is_rescored_per_investor(market, eval_rows, rf):
    close, _, _ = market
    wk = simulate(BuyAndHold(), eval_rows, close, rf, GOALS)
    lo, hi = (wk[wk.goal == g.name].reset_index(drop=True) for g in GOALS)
    pd.testing.assert_series_equal(lo["ret"], hi["ret"])            # same portfolio for everyone
    assert (hi["U"] <= lo["U"] + 1e-15).all()                         # a more risk-averse investor scores it lower
    first = wk.iloc[0]
    assert first["turnover"] == pytest.approx(1.0) and first["cost"] == pytest.approx(0.001)
