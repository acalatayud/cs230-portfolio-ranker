"""Every strategy must return valid weights that respect the goal."""
import pandas as pd
import pytest

from portfolio_ranker.config import N_DROP, TOP_K
from portfolio_ranker.goals import Goal, is_excluded
from portfolio_ranker.strategies.base import MarketContext
from portfolio_ranker.strategies.baselines import MeanVariance, RuleBasedRanker, SpyCash, TopKDropout

ESG = Goal("esg", risk_aversion=3.0, max_drawdown=0.3, excluded=("tobacco", "oil"))


@pytest.fixture(scope="module")
def week(market, dataset):
    close, _, _ = market
    rows, _ = dataset
    d = rows.loc[rows.split == "val", "date"].min()
    pred = rows[rows.date == d].set_index("ticker").copy()
    pred["sigma_hat"] = pred["vol20"]
    pred["score"] = pred["mom5"].rank() - pred["mom5"].rank().mean()
    pred["r_hat"] = 0.002 + 0.001 * pred["score"] / pred["score"].abs().max()
    ctx = MarketContext(close=close.loc[:d], cash_ret=float(pred["cash_ret"].iloc[0]))
    return pred, ctx


def _check_valid(w, goal):
    assert w.sum() == pytest.approx(1.0, abs=1e-6)
    assert (w >= -1e-9).all()
    stocks = w.drop("CASH", errors="ignore")
    assert (stocks <= goal.max_weight + 1e-6).all()
    assert not any(is_excluded(t, goal) for t in stocks.index)


@pytest.mark.parametrize("strategy", [MeanVariance("mv"), MeanVariance("mv-hist", mu="historical", sigma="historical"),
                                      RuleBasedRanker("test")])
def test_goal_aware_weights_are_valid(strategy, week):
    pred, ctx = week
    w = strategy.weights(pred, pd.Series({"CASH": 1.0}), ESG, ctx)
    _check_valid(w / w.sum(), ESG)


def test_spy_cash_share():
    w = SpyCash(ratio=4.5).weights(None, None, Goal("g", risk_aversion=9.0, max_drawdown=0.2), None)
    assert w["SPY"] == pytest.approx(0.5) and w["CASH"] == pytest.approx(0.5)


def test_top_k_dropout_replaces_at_most_n_drop(week):
    pred, ctx = week
    s = TopKDropout("test")
    first = s.weights(pred, pd.Series({"CASH": 1.0}), ESG, ctx)
    assert len(first) == TOP_K
    reversed_pred = pred.assign(score=-pred["score"])
    second = s.weights(reversed_pred, first, ESG, ctx)
    assert len(set(first.index) - set(second.index)) <= N_DROP
