"""The investor score and the weekly simulation."""
import numpy as np
import pandas as pd
import pytest

from portfolio_ranker.evaluation.backtest import hold_week, simulate
from portfolio_ranker.goals import Goal
from portfolio_ranker.strategies.baselines import AllCash, BuyAndHold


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
    from portfolio_ranker.data.features import cash_rate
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


def test_holding_ends_at_the_next_decision_in_holiday_weeks():
    """A week with a holiday has 4 trading days: the portfolio is held 4 days, never into the next week."""
    from portfolio_ranker.data.features import holding_days
    days = pd.bdate_range("2019-06-24", "2019-07-19").drop(pd.Timestamp("2019-07-04"))   # Independence Day
    h = holding_days(days)
    assert h[pd.Timestamp("2019-06-28")] == 4            # next week (Jul 1-5) has 4 trading days
    assert h[pd.Timestamp("2019-07-05")] == 5
    pos = pd.Series(np.arange(len(days)), index=days)
    for d, n in h.items():                                # the window never passes the next decision date
        nxt = h.index[h.index > d]
        if len(nxt):
            assert pos[d] + n == pos[nxt[0]]


def test_simulate_does_not_count_a_day_twice_in_holiday_weeks(market, eval_rows, rf):
    """The week before a holiday week earns exactly the 4 days up to the next decision, not 5."""
    close, _, _ = market
    weeks = sorted(eval_rows["date"].unique())[:6]
    holiday = close.index[close.index.get_loc(weeks[2]) + 2]      # a weekday after decision 3 becomes a holiday
    c = close.drop(holiday)
    wk = simulate(AllCash(), eval_rows[eval_rows["date"].isin(weeks)], c, rf, GOALS[:1]).set_index("date")
    r = rf.reindex(c.index).fillna(0.0)
    for d, nxt in zip(weeks[:-1], weeks[1:], strict=True):
        days = c.index[(c.index > d) & (c.index <= nxt)]
        assert wk.loc[d, "cash_ret"] == pytest.approx(np.prod(1 + r[days]) - 1, rel=1e-12)
    assert ((c.index > weeks[2]) & (c.index <= weeks[3])).sum() == 4
