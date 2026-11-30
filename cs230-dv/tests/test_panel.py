"""The panel pipeline: holding periods, backtest accounting, point-in-time features (no look-ahead), earnings
parsing, alignment by ticker name, and the guarantees of the certified ranker on a changing universe."""
import copy

import numpy as np
import pandas as pd
import pytest
import torch

from portfolio_ranker.goals import EXTRA_GOALS, GOALS
from portfolio_ranker.panel import backtest as BT
from portfolio_ranker.panel import earnings as E
from portfolio_ranker.panel import features as F
from portfolio_ranker.panel.baselines import YearStats
from portfolio_ranker.panel.data import H, align_columns, synthetic_panel


@pytest.fixture(scope="module")
def panel():
    return synthetic_panel(n_tickers=30, n_univ=20, start="2008-01-01", end="2016-12-31")


def _with_news_and_earnings(P, tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    D, T = len(P.days), len(P.tickers)
    has = (rng.random((D, T)) < 0.2).astype(np.float32)
    P.extra.update(news_sent=(rng.uniform(-1, 1, (D, T)) * has).astype(np.float32),
                   news_lcount=(np.log1p(rng.integers(1, 4, (D, T))) * has).astype(np.float32), news_has=has)
    days = P.days[rng.choice(np.arange(300, D - 5), 200)]
    pd.DataFrame({"ticker": rng.choice(P.tickers, 200), "day": days}).to_csv(tmp_path / "announcements.csv",
                                                                               index=False)
    pd.DataFrame({"ticker": rng.choice(P.tickers, 150), "filed": P.days[rng.choice(np.arange(300, D - 5), 150)],
                  "sue": rng.normal(0, 2, 150)}).to_csv(tmp_path / "sue.csv", index=False)
    F.load_earnings(P, tmp_path)
    return P


def test_holding_period_ends_at_the_next_decision(panel):
    P = panel
    lens = np.array([P.hold_len(w) for w in range(P.n_weeks - 1)])
    np.testing.assert_array_equal(lens, np.minimum(np.diff(P.dec_idx), H))
    assert (lens < H).any(), "the synthetic calendar has holiday weeks"
    w = int(np.argmax(lens < H))
    r, rf = P.fwd(w, pad=True)
    assert r.shape[0] == H and (r[lens[w]:] == 0).all() and (rf[lens[w]:] == 0).all()


def test_weeks_between_purges_holding_periods_that_cross_the_end(panel):
    P = panel
    for w in P.weeks_between("2012-01-01", "2012-12-31"):
        assert P.days[P.dec_idx[w] + P.hold_len(w)] <= pd.Timestamp("2012-12-31")


def test_all_cash_earns_the_cash_rate_and_leavers_are_sold(panel):
    P = panel
    g = GOALS[0]
    weeks = np.arange(100, 110)
    df = BT.backtest(P, weeks, lambda w, h, goal: np.zeros(P.n_stocks), g)
    np.testing.assert_allclose(df["R"], df["rf"], rtol=1e-6)
    leaver = int(P.univ[100][0])
    start = {leaver: 0.5}                                            # held, maybe no longer in the universe
    df = BT.backtest(P, weeks[:1], lambda w, h, goal: h, g, start_hold=start)
    if leaver not in set(P.univ[100].tolist()):
        assert df["turnover"].iloc[0] == pytest.approx(0.5)


def test_bootstrap_and_holm():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.002, 0.01, 300), rng.normal(0.0, 0.01, 300)
    d, lo, hi, p = BT.block_bootstrap_diff(a, a)
    assert d == 0 and lo == 0 and hi == 0
    d, lo, hi, p = BT.block_bootstrap_diff(a, b)
    assert lo < d < hi and 0 < p <= 1
    assert BT.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def _features(P, w):
    z, m = F.week_features(P, w, use_news=True, use_earnings=True)
    return np.concatenate([z.ravel(), m])


def test_features_do_not_look_ahead(panel, tmp_path):
    """Shock every return, news item and earnings event after a cutoff: nothing on or before it changes."""
    P = _with_news_and_earnings(copy.deepcopy(panel), tmp_path)
    w_cut = 250
    cut = P.dec_idx[w_cut]
    before = {w: _features(P, w) for w in range(w_cut - 10, w_cut + 1)}
    Q = copy.deepcopy(P)
    Q.ret[cut + 1:] *= -3.0
    Q.spy_ret[cut + 1:] *= -3.0
    Q.logdv[cut + 1:] += 2.0
    for k in ("news_sent", "news_lcount", "news_has", "earn_ann", "earn_ear", "earn_sue"):
        Q.extra[k][cut + 1:] = np.random.default_rng(1).normal(size=Q.extra[k][cut + 1:].shape)
    for w, f in before.items():
        np.testing.assert_allclose(_features(Q, w), f, err_msg=f"week {w} changed")


def test_earnings_return_is_known_only_after_the_announcement(panel, tmp_path):
    P = copy.deepcopy(panel)
    k = 400
    pd.DataFrame({"ticker": [P.tickers[3]], "day": [P.days[k]]}).to_csv(tmp_path / "announcements.csv", index=False)
    F.load_earnings(P, tmp_path)
    assert P.extra["earn_ear"][k, 3] == 0 and P.extra["earn_ear"][k + 1, 3] != 0
    assert P.extra["earn_ann"][k, 3] == 1


def test_market_features_are_standardized_with_earlier_years_only(panel):
    P = panel
    weeks = np.arange(P.n_weeks)
    raw = np.stack([F.market_price_features(P, w) for w in weeks])
    z = F.standardize_by_year(P, raw, weeks)
    later = raw.copy()
    years = np.array([P.date(w).year for w in weeks])
    later[years == years.max()] *= 10                                   # change the last year only
    z2 = F.standardize_by_year(P, later, weeks)
    np.testing.assert_allclose(z2[years < years.max()], z[years < years.max()])


def test_year_stats_use_earlier_years_only(panel):
    P = panel
    s1 = YearStats(P)
    Q = copy.deepcopy(P)
    w = int(np.where([Q.date(v).year == 2014 for v in range(Q.n_weeks)])[0][0])
    Q.ret[Q.dec_idx[w] + 1:] += 0.01
    Q.spy_ret[Q.dec_idx[w] + 1:] += 0.01
    s2 = YearStats(Q)
    assert s1.mu(w) == pytest.approx(s2.mu(w)) and s1.spy_ratio(w) == pytest.approx(s2.spy_ratio(w))


def test_align_columns_matches_by_ticker_name(panel):
    P = panel
    src = np.array(["XXX", P.tickers[5], P.tickers[2]])
    a = np.arange(len(P.days) * 3, dtype=np.float32).reshape(len(P.days), 3)
    out = align_columns({"v": a}, src, P)["v"]
    np.testing.assert_array_equal(out[:, 5], a[:, 1])
    np.testing.assert_array_equal(out[:, 2], a[:, 2])
    assert (out[:, 0] == 0).all()


def test_effective_day_moves_after_close_releases_to_the_next_day():
    acc = pd.Series(["2015-01-27T21:31:00.000Z", "2015-01-27T12:00:00.000Z", "2015-07-21T19:59:00.000Z"])
    days = E.effective_day(acc)
    assert list(days.dt.strftime("%Y-%m-%d")) == ["2015-01-28", "2015-01-27", "2015-07-21"]


def test_quarterly_eps_derives_q4_and_sue_uses_the_same_quarter_last_year():
    units = []
    for fy in range(2010, 2016):
        s = pd.Timestamp(f"{fy}-01-01")
        for q in range(3):
            st, en = s + pd.DateOffset(months=3 * q), s + pd.DateOffset(months=3 * q + 3) - pd.Timedelta(days=1)
            units.append(dict(start=str(st.date()), end=str(en.date()), val=1.0 + 0.1 * (fy - 2010) + 0.01 * q,
                              filed=str((en + pd.Timedelta(days=30)).date()), form="10-Q"))
        units.append(dict(start=f"{fy}-01-01", end=f"{fy}-12-31", val=4 * (1.0 + 0.1 * (fy - 2010)) + 0.5,
                          filed=f"{fy + 1}-02-20", form="10-K"))
    units.append(dict(start="2011-01-01", end="2011-03-31", val=99.0, filed="2013-05-01", form="10-Q"))  # restated
    q = E.quarterly_eps(units)
    assert len(q) == 24
    first_q1 = q[q.period_end == pd.Timestamp("2011-03-31")]["eps"].iloc[0]
    assert first_q1 == pytest.approx(1.1)                                # first report, not the restatement
    q4 = q[q.period_end == pd.Timestamp("2012-12-31")].iloc[0]
    assert q4.eps == pytest.approx(4 * 1.2 + 0.5 - (1.2 + 1.21 + 1.22))
    s = E.sue_table(q)
    assert s["sue"].iloc[:8].isna().all() and s["sue"].iloc[-4:].notna().all()


def test_certified_policy_on_the_panel_keeps_investors_ordered(panel):
    """C1 on executed portfolios over a changing universe, with a randomly perturbed (not just zero) network."""
    from portfolio_ranker.panel.backtest import consistency_violations
    from portfolio_ranker.panel.policy import FamilyState, Inputs, build_arrays, decide, train_policy
    from portfolio_ranker.params import CertifiedConfig
    P = panel
    stats = YearStats(P)
    weeks = np.arange(150, 200)
    T = build_arrays(P, weeks, stats, Inputs(rank=10))
    cfg = CertifiedConfig(max_epochs=0)
    model, _ = train_policy(T, (0, 30), cfg, seed=0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    goals = GOALS[:4] + EXTRA_GOALS
    W = decide([model], T, (0, len(weeks)), cfg, FamilyState(goals, P.n_stocks, 1.0))
    for x in W.values():
        assert (x >= -1e-9).all() and x.sum() <= 1 + 1e-6 and x.max() <= 0.10 + 1e-6
    rates = consistency_violations(W, goals, lambda w, x: float(x @ x))
    assert rates["any"] == 0.0


@pytest.mark.slow
def test_panel_run_end_to_end(tmp_path):
    from portfolio_ranker.panel.run import main
    main([str(tmp_path), "--synthetic", "--seeds", "1", "--wf-epochs", "1", "--wf-folds", "1", "--no-published"])
    ce = pd.read_csv(tmp_path / "ce_by_goal.csv", index_col=0)
    assert "Certified ranker v2 (ours)" in ce.index and np.isfinite(ce.to_numpy()).all()
    cons = pd.read_csv(tmp_path / "consistency.csv").set_index("strategy")
    assert cons.loc["Certified ranker v2 (ours)", "any"] == 0.0
