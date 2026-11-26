"""The goal-conditioned ranker: its guarantees (valid weights, residual start, exclusions, turnover
cap), its training signal (matches the backtest) and its inputs (no leakage)."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from cs230_baselines.backtest import hold_week, utility
from cs230_baselines.config import MAX_W
from cs230_baselines.features import RISK_FEATURES, normalize
from cs230_baselines.goals import GOALS, Goal
from cs230_baselines.pipeline import cross_fitted_sigma
from cs230_baselines.ranker import BaseQP, GoalRanker, RankerConfig, RankerStrategy, capped_softmax, goal_vector
from cs230_baselines.ranker.data import MARKET_COLS, STOCK_COLS
from cs230_baselines.ranker.model import week_utility

N, F, M = 12, len(STOCK_COLS) + 1, len(MARKET_COLS)


def _inputs(B=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(B, N, generator=g)
    x = MAX_W * x / x.max(1, keepdim=True).values * 0.9        # a valid base: every weight below the cap
    h = torch.rand(B, N, generator=g) * 0.05
    return (torch.randn(B, N, F, generator=g), torch.randn(B, M, generator=g), x, h,
            torch.randn(B, 5, generator=g), torch.ones(B, N, dtype=torch.bool))


def test_capped_softmax_is_a_valid_portfolio():
    s = torch.randn(64, N + 1) * 5
    s[:, 3] = float("-inf")                                    # masked stock
    p = capped_softmax(s, cap=0.1)
    assert torch.allclose(p.sum(-1), torch.ones(64), atol=1e-5)
    assert (p >= 0).all() and (p[:, :-1] <= 0.1 + 1e-6).all() and (p[:, 3] == 0).all()


def test_untrained_ranker_targets_the_base_portfolio():
    model = GoalRanker(F, M)
    z, m, x, h, g, allowed = _inputs()
    w, target, band = model(z, m, x, h, g, allowed, MAX_W)
    assert torch.allclose(target, x, atol=1e-4)                # residual design: starts at the baseline
    assert torch.allclose(band, torch.full_like(band, 0.01), atol=1e-6)
    assert torch.allclose(w, torch.minimum(torch.maximum(h, target - band), target + band), atol=1e-6)


def test_no_trade_band_trades_only_to_its_edge():
    model = GoalRanker(F, M, band=0.02)
    z, m, x, h, g, allowed = _inputs()
    x[:, 0], h[:, 0] = 0.09, 0.0          # far below target: buy up to target - band
    x[:, 1], h[:, 1] = 0.05, 0.06         # inside the band: no trade
    w, _, _ = model(z, m, x, h, g, allowed, MAX_W)
    assert torch.allclose(w[:, 0], torch.full((3,), 0.07), atol=1e-4)
    assert torch.allclose(w[:, 1], h[:, 1], atol=1e-6)


def test_excluded_stocks_are_sold_and_never_bought():
    model = GoalRanker(F, M)
    z, m, x, h, g, allowed = _inputs()
    allowed[:, :2] = False
    h[:, :2] = 0.05
    w, target, _ = model(z, m, x, h, g, allowed, MAX_W)
    assert (w[:, :2] == 0).all() and (target[:, :2] == 0).all()


def test_turnover_cap_and_weight_cap():
    model = GoalRanker(F, M)
    z, m, x, h, g, allowed = _inputs()
    h = torch.zeros_like(h)
    w, _, _ = model(z, m, x, h, g, allowed, MAX_W, max_turnover=0.05)
    assert ((w - h).abs().sum(1) <= 0.05 + 1e-6).all()
    assert (w <= MAX_W + 1e-6).all() and (w.sum(1) <= 1 + 1e-6).all()


def test_training_signal_matches_the_backtest():
    rng = np.random.default_rng(0)
    w, h = rng.dirichlet(np.ones(N + 1))[:N], rng.dirichlet(np.ones(N + 1))[:N]
    r, rf = rng.normal(0, 0.02, (5, N)), np.full(5, 1e-4)
    goal = Goal("g", risk_aversion=9.0, max_drawdown=0.2, loss_aversion=0.2)
    R, end = hold_week(w, r, rf)
    expected = utility(goal, R, 0.001 * np.abs(w - h).sum())
    t = lambda a: torch.tensor(a, dtype=torch.float64)[None]   # noqa: E731
    U, end_t, _, _ = week_utility(t(w), t(h), t(r), t(rf), t(9.0)[0:1], t(0.2)[0:1], 0.001)
    assert float(U) == pytest.approx(expected, rel=1e-9)
    np.testing.assert_allclose(end_t[0].numpy(), end, rtol=1e-9)


def test_base_portfolio_gets_safer_with_risk_aversion():
    rng = np.random.default_rng(0)
    A = rng.normal(0, 0.02, (N, N))
    cov = A @ A.T + np.diag(np.full(N, 4e-4))
    qp = BaseQP(N)
    var = []
    for gamma in (3, 9, 18, 35):
        x = qp.solve(cov, 0.002, 0.0003, gamma, np.full(N, MAX_W))
        assert (x <= MAX_W + 1e-6).all() and x.sum() <= 1 + 1e-6
        var.append(x @ cov @ x)
    assert all(a >= b - 1e-12 for a, b in zip(var, var[1:], strict=False))


def test_goal_vector_orders_investors():
    g = [goal_vector(Goal("g", risk_aversion=a, max_drawdown=0.2))[0] for a in (3, 5, 9, 18, 26, 35)]
    assert np.all(np.diff(g) > 0)
    near_limit = goal_vector(Goal("g", risk_aversion=9, max_drawdown=0.2), drawdown=0.15)
    assert near_limit[4] == pytest.approx(0.75)


def test_cross_fitted_risk_forecasts_never_see_their_own_year(dataset):
    """Changing next-week realized variance in one year must not change that year's forecasts."""
    rows, _ = dataset
    rows = normalize(rows, RISK_FEATURES)
    rows = rows[rows.split.isin(["train", "train_dev"])].reset_index(drop=True)
    cols = [f"{c}_z" for c in RISK_FEATURES]
    a = cross_fitted_sigma(rows, cols)
    year = rows.date.dt.year == rows.date.dt.year.min()
    shocked = rows.copy()
    shocked.loc[year, "fwd_rv"] *= 10
    b = cross_fitted_sigma(shocked, cols)
    np.testing.assert_allclose(a[year.to_numpy()], b[year.to_numpy()])
    assert not np.allclose(a[~year.to_numpy()], b[~year.to_numpy()])


def test_ranker_strategy_weights_are_valid(market, dataset):
    close, _, _ = market
    rows, _ = dataset
    tickers = sorted(rows.ticker.unique())
    rows = normalize(rows, ["mkt_mom20", "mkt_vol20", "vix", "t10y"])
    from cs230_baselines.features import TAB_FEATURES, cross_sectional_rank
    rows = cross_sectional_rank(rows, TAB_FEATURES)
    d = rows.loc[rows.split == "val", "date"].min()
    pred = rows[rows.date == d].set_index("ticker").assign(sigma_hat=lambda p: p["vol20"])
    esg = next(g for g in GOALS if g.excluded)
    strat = RankerStrategy("r", [GoalRanker(F, M)], tickers, 0.002, RankerConfig(), BaseQP(len(tickers)), {})
    w = strat.weights(pred, pd.Series({"CASH": 1.0}), esg, {"close": close.loc[:d], "cash_ret": 3e-4,
                                                            "drawdown": 0.0})
    assert w.sum() == pytest.approx(1.0) and (w >= 0).all()
    assert (w.drop("CASH") <= MAX_W + 1e-6).all()
    assert not any(t in ("MO", "XOM", "CVX", "COP") for t in w.index)


@pytest.mark.slow
def test_pipeline_with_ranker(tmp_path):
    from cs230_baselines.cli import main
    comparison = main(["--synthetic", "--no-lstm", "--ranker", "--ranker-seeds", "1", "--ranker-epochs", "1",
                       "--results-dir", str(tmp_path)])
    out = tmp_path / "synthetic_val"
    assert {"Certified ranker (ours)", "Goal-conditioned ranker, consistency by penalty"} <= set(comparison.ce.index)
    assert {"gamma=5 (unseen)", "gamma=26 (unseen)", "gamma=9, loss-averse"} <= set(comparison.ce.columns)
    assert (out / "ranker_training.csv").exists() and list((out / "ranker").glob("*.pt"))
    assert json.loads((out / "run.json").read_text())["args"]["ranker"] is True
