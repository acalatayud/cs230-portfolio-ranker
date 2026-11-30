"""The certified ranker's two guarantees, checked on networks with random weights (so they test
the construction, not a lucky training run) and on adversarial return sequences."""
import numpy as np
import pytest
import torch

from portfolio_ranker.config import MAX_W
from portfolio_ranker.data.features import MARKET_FEATURES, TAB_FEATURES, cash_rate, cross_sectional_rank, normalize
from portfolio_ranker.data.weeks import MARKET_COLS, STOCK_COLS
from portfolio_ranker.evaluation.backtest import simulate
from portfolio_ranker.goals import EXTRA_GOALS, GOALS, Goal, more_cautious
from portfolio_ranker.model.base_qp import BaseQP
from portfolio_ranker.model.certified import CertifiedPolicy, drift, family_step
from portfolio_ranker.model.controller import LossLimitController
from portfolio_ranker.model.layers import cap_renorm
from portfolio_ranker.params import CertifiedConfig
from portfolio_ranker.strategies.certified import CertifiedRankerStrategy

N, F, M = 12, len(STOCK_COLS) + 1, len(MARKET_COLS)


def _random_policy(seed=0, scale=1.0):
    torch.manual_seed(seed)
    model = CertifiedPolicy(F, M, dropout=0.0)
    with torch.no_grad():                       # untrained heads start at zero: perturb everything
        for p in model.parameters():
            p.add_(torch.randn_like(p) * scale)
    return model.eval()


def test_cap_renorm_is_a_valid_mix():
    q = cap_renorm(torch.rand(50, 40) ** 4, 0.1)
    assert torch.allclose(q.sum(1), torch.ones(50), atol=1e-5) and (q <= 0.1 + 1e-6).all() and (q >= 0).all()


@pytest.mark.parametrize("seed", range(5))
def test_exposure_is_monotone_in_risk_and_loss_aversion(seed):
    model = _random_policy(seed)
    m, rho = torch.randn(64, M), torch.rand(64) * 30 + 0.1
    gammas = torch.tensor([1.5, 3, 5, 9, 18, 26, 35, 80.0]).expand(64, -1)
    e = model.exposure(m, rho, gammas, torch.zeros_like(gammas))
    assert (e[:, 1:] <= e[:, :-1] + 1e-7).all()
    kappas = torch.tensor([0.0, 0.1, 0.2, 0.5, 1.0]).expand(64, -1)
    e = model.exposure(m, rho, torch.full_like(kappas, 9.0), kappas)
    assert (e[:, 1:] <= e[:, :-1] + 1e-7).all()


@pytest.mark.parametrize("seed", range(5))
def test_trading_and_drift_keep_the_order(seed):
    """Ordered investors (gamma ascending) with ordered holdings stay ordered after trading and drift."""
    model = _random_policy(seed)
    g = torch.Generator().manual_seed(seed)
    B, G = 16, 5
    gam = torch.tensor([3.0, 5, 9, 18, 35]).expand(B, G)
    x_prev = torch.sort(torch.rand(B, G, generator=g), dim=1, descending=True).values
    p_prev = cap_renorm(torch.rand(B, N, generator=g), MAX_W)
    allowed = torch.ones(B, N, dtype=torch.bool)
    A = torch.randn(B, N, N, generator=g) * 0.02
    cov = A @ A.transpose(1, 2) + 1e-4 * torch.eye(N)
    p, x, _, _ = family_step(model, torch.randn(B, N, F, generator=g), torch.randn(B, M, generator=g),
                             cap_renorm(torch.rand(B, N, generator=g), MAX_W), allowed, cov,
                             torch.full((B,), 0.003), p_prev, x_prev, gam, torch.zeros(B, G))
    assert (x[:, 1:] <= x[:, :-1] + 1e-7).all()
    assert torch.allclose(p.sum(1), torch.ones(B), atol=1e-5) and (p <= MAX_W + 1e-6).all()
    r = torch.randn(B, 5, N, generator=g) * 0.05
    _, x2 = drift(p, x, r, torch.full((B, 5), 1e-4))
    assert (x2[:, 1:] <= x2[:, :-1] + 1e-7).all()


def test_controller_guarantee_holds_against_an_adversary():
    """The market crashes every week the exposure is above the limit: breaches still stay within
    alpha + (log(1/L) + eta) / (eta T), and the caps keep the investors' order."""
    goals = [Goal(f"g{i}", risk_aversion=g, max_drawdown=0.2, weekly_loss_limit=L, breach_rate=0.05)
             for i, (g, L) in enumerate([(3, 0.06), (9, 0.04), (18, 0.03), (35, 0.02)])]
    eta, T = 1.0, 2000
    ctrl = LossLimitController(goals, eta)
    breaches = {g.name: 0 for g in goals}
    for _ in range(T):
        caps = ctrl.caps()
        assert all(caps[a.name] <= caps[b.name] + 1e-12 for a in goals for b in goals if more_cautious(a, b))
        for g in goals:
            ret = -caps[g.name] if caps[g.name] > g.weekly_loss_limit else 0.01   # worst case
            breaches[g.name] += ret < -g.weekly_loss_limit
            ctrl.update(g, ret)
    for g in goals:
        bound = g.breach_rate + (np.log(1 / g.weekly_loss_limit) + eta) / (eta * T)
        assert breaches[g.name] / T <= bound


def test_executed_portfolios_are_consistent_every_week(market, dataset):
    """Full backtest with a random-weight network: within each family, every week, a more cautious
    investor holds a smaller multiple of the same mix, so less of every stock and less variance."""
    close, _, fred = market
    rows, _ = dataset
    rows = cross_sectional_rank(normalize(rows, MARKET_FEATURES), TAB_FEATURES)
    ev = rows[rows.split == "val"].copy()
    ev["sigma_hat"] = ev["vol20"]
    ev = ev[ev.date <= ev.date.unique()[25]]
    tickers = sorted(rows.ticker.unique())
    goals = GOALS + EXTRA_GOALS
    strat = CertifiedRankerStrategy("c", [_random_policy(1, 0.3), _random_policy(2, 0.3)], tickers, 0.003,
                                    CertifiedConfig(controller_eta=2.0), BaseQP(len(tickers)), {}, goals)
    simulate(strat, ev, close, cash_rate(fred, close.index), goals)
    checked = 0
    for fam in strat.families.values():
        for d in ev.date.unique():
            w = {g.name: fam.cache[(g.name, d)].drop("CASH").reindex(tickers).fillna(0.0) for g in fam.goals}
            for a in fam.goals:
                for b in fam.goals:
                    if more_cautious(a, b):
                        assert (w[a.name] <= w[b.name] + 1e-9).all()
                        sa, sb = w[a.name].sum(), w[b.name].sum()
                        if sb > 1e-9:          # proportional: same mix
                            np.testing.assert_allclose(w[a.name] / max(sa, 1e-12) * (sa > 0),
                                                       w[b.name] / sb * (sa > 0), atol=1e-6)
                        checked += 1
    assert checked > 100


def test_risk_miss_uses_only_weeks_up_to_t_minus_2():
    from portfolio_ranker.data.weeks import risk_miss
    rng = np.random.default_rng(0)
    pv, rv = rng.uniform(1e-4, 2e-4, 60), rng.uniform(1e-4, 4e-4, 60)
    a = risk_miss(pv, rv)
    t = 30
    rv2, pv2 = rv.copy(), pv.copy()
    rv2[t - 1:] *= 50                                   # change week t-1 and everything after it
    pv2[t - 1:] *= 0.1
    np.testing.assert_allclose(risk_miss(pv2, rv2)[:t + 1], a[:t + 1])
    assert np.all(np.abs(a) <= 2.0) and a[0] == 0.0


@pytest.mark.parametrize("seed", range(3))
def test_exposure_stays_monotone_and_bounded_with_risk_miss(seed):
    model = _random_policy(seed, scale=3.0)
    m, rho = torch.randn(64, M) * 10, torch.rand(64) * 30 + 0.1
    miss = torch.randn(64) * 5
    gammas = torch.tensor([3.0, 5, 9, 18, 26, 35]).expand(64, -1)
    e = model.exposure(m, rho, gammas, torch.zeros_like(gammas), miss)
    assert (e[:, 1:] <= e[:, :-1] + 1e-7).all() and (e >= 0).all() and (e <= 1).all()


def test_risk_miss_rule_keeps_the_order():
    model = _random_policy(4)
    g = torch.Generator().manual_seed(4)
    B, G = 8, 4
    gam = torch.tensor([3.0, 9, 18, 35]).expand(B, G)
    A = torch.randn(B, N, N, generator=g) * 0.02
    cov = A @ A.transpose(1, 2) + 1e-4 * torch.eye(N)
    p, x, _, e = family_step(model, torch.randn(B, N, F, generator=g), torch.randn(B, M, generator=g),
                             cap_renorm(torch.rand(B, N, generator=g), MAX_W), torch.ones(B, N, dtype=torch.bool), cov,
                             torch.full((B,), 0.003), torch.zeros(B, N), torch.zeros(B, G), gam, torch.zeros(B, G),
                             miss=torch.randn(B, generator=g) * 2, miss_rule=0.5)
    assert (x[:, 1:] <= x[:, :-1] + 1e-7).all() and (e <= 1).all()


def test_week_slicing_round_trip():
    import pandas as pd

    from portfolio_ranker.data.weeks import WeekData, concat_weeks, slice_weeks
    dates = list(pd.date_range("2016-01-01", periods=10, freq="W-FRI"))
    w = WeekData(dates=dates, tickers=["A"], z=np.zeros((10, 1, 1)), m=np.zeros((10, 1)), valid=np.ones((10, 1), bool),
                 cov=np.zeros((10, 1, 1)), r=np.arange(10.0)[:, None, None], rf=np.zeros((10, 5)),
                 base=np.zeros((10, 1, 1)), mu_excess=np.zeros(10), pv=np.ones(10), rv=np.ones(10), miss=np.zeros(10),
                 base_ca=np.zeros((10, 1)), ca_end=np.zeros(1))
    a, b = slice_weeks(w, end=dates[3]), slice_weeks(w, start=dates[4])
    assert len(a.dates) == 4 and len(b.dates) == 6
    np.testing.assert_array_equal(concat_weeks(a, b).r, w.r)


def test_cost_aware_base_trades_less():
    """With the trading-cost term, the base portfolio moves less from its current holdings."""
    rng = np.random.default_rng(0)
    A = rng.normal(0, 0.02, (N, N))
    cov = A @ A.T + np.diag(np.full(N, 4e-4))
    free, aware = BaseQP(N), BaseQP(N, cost=0.001)
    h = free.solve(cov, 0.002, 0.0003, 9, np.full(N, MAX_W))
    cov2 = cov * np.outer(rng.uniform(0.8, 1.25, N), rng.uniform(0.8, 1.25, N))
    cov2 = (cov2 + cov2.T) / 2 + np.diag(np.full(N, 1e-4))
    move_free = np.abs(free.solve(cov2, 0.002, 0.0003, 9, np.full(N, MAX_W)) - h).sum()
    move_aware = np.abs(aware.solve(cov2, 0.002, 0.0003, 9, np.full(N, MAX_W), h=h) - h).sum()
    assert move_aware < move_free


def test_drift_holdings_matches_hold_week():
    from portfolio_ranker.data.weeks import drift_holdings
    from portfolio_ranker.evaluation.backtest import hold_week
    rng = np.random.default_rng(1)
    h, r, rf = rng.dirichlet(np.ones(N + 1))[:N], rng.normal(0, 0.02, (5, N)), np.full(5, 1e-4)
    np.testing.assert_allclose(drift_holdings(h, r, rf), hold_week(h, r, rf)[1])
