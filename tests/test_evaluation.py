import numpy as np
import pandas as pd
import pytest

from portfolio_ranker.evaluation.metrics import forecast_metrics, metrics
from portfolio_ranker.evaluation.stats import block_bootstrap_diff
from portfolio_ranker.goals import Goal


def test_bootstrap_of_identical_series_is_zero():
    u = np.random.default_rng(0).normal(0, 0.01, 77)
    assert block_bootstrap_diff(u, u) == (0.0, 0.0, 0.0)


def test_bootstrap_of_constant_gap_is_exact():
    u = np.random.default_rng(0).normal(0, 0.01, 77)
    d, lo, hi = block_bootstrap_diff(u + 0.001, u)
    assert d == pytest.approx(0.052) and lo == pytest.approx(0.052) and hi == pytest.approx(0.052)


def test_bootstrap_interval_covers_estimate():
    rng = np.random.default_rng(0)
    d, lo, hi = block_bootstrap_diff(rng.normal(0.001, 0.02, 200), rng.normal(0, 0.02, 200))
    assert lo < d < hi


def test_perfect_forecast_has_rank_ic_one():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"date": np.repeat(pd.date_range("2020-01-03", periods=10, freq="W-FRI"), 20),
                         "fwd_alpha": rng.normal(0, 0.02, 200)})
    m = forecast_metrics(rows, rows["fwd_alpha"].to_numpy())
    assert m["rank_IC"] == pytest.approx(1.0) and m["hit_rate"] == 1.0


def test_ce_is_annualized_mean_utility():
    goal = Goal("g", risk_aversion=9.0, max_drawdown=0.2)
    wk = pd.DataFrame({"goal": "g", "date": pd.date_range("2020-01-03", periods=4, freq="W-FRI"),
                       "U": [0.01, -0.02, 0.0, 0.005], "ret": [0.01, -0.02, 0.0, 0.005], "cash_ret": 0.0,
                       "turnover": 0.0, "cost": 0.0, "invested": 1.0, "drawdown": 0.0, "ex_ante_risk": 0.02,
                       "excluded_held": False})
    m = metrics(wk, [goal]).iloc[0]
    assert m["CE_return"] == pytest.approx(52 * np.mean([0.01, -0.02, 0.0, 0.005]))
    assert m["violation_rate"] == 0.0
