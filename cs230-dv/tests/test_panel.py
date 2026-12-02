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


# ---------------------------------------------------------------- skill gate (C3) and return targets

def test_skill_gate_rarely_opens_for_a_forecast_without_skill():
    """C3: under no skill (conditional mean IC <= 0) the gate opens on at most `level` of the paths, ever."""
    from portfolio_ranker.panel.skill import LEVEL, log_wealth
    rng = np.random.default_rng(0)
    paths, weeks = 2000, 600
    for drift in (0.0, -0.01):
        x = np.clip(rng.normal(drift, 0.1, (paths, weeks)), -1, 1)
        opened = np.mean([log_wealth(row).max() >= np.log(1 / LEVEL) for row in x])
        assert opened <= LEVEL, f"drift {drift}: opened on {opened:.1%} of paths"
    # dependent weeks with volatility that reacts to the past: still no skill
    x = np.zeros((paths, weeks))
    for t in range(1, weeks):
        x[:, t] = np.clip(rng.normal(0, 0.05 + 0.5 * np.abs(x[:, t - 1])), -1, 1)
    assert np.mean([log_wealth(row).max() >= np.log(1 / LEVEL) for row in x]) <= LEVEL


def test_skill_gate_opens_for_a_skilled_forecast_and_uses_finished_weeks_only(panel):
    from portfolio_ranker.panel.skill import SkillGate, log_wealth
    assert log_wealth(np.full(10, np.nan)).max() == 0.0                      # no forecast: no bet
    P = copy.deepcopy(panel)
    rng = np.random.default_rng(0)
    a = np.full((P.n_weeks, len(P.tickers)), np.nan, np.float32)
    for w in range(100, P.n_weeks - 1):                                      # forecasts start at week 100
        r, _ = P.fwd(w)
        a[w, P.univ[w]] = r.sum(0) + rng.normal(0, 0.03, P.n_stocks)         # noisy view of next week's return
    P.extra["x_alpha"] = a
    g = SkillGate(P, "x_alpha")
    assert not g.open[:101].any() and g.weight(100) == 0.0                   # nothing realized yet
    assert g.open[-1] and 0 < g.weight(P.n_weeks - 1) <= 0.10
    w_cut = 250
    Q = copy.deepcopy(P)
    Q.ret[P.dec_idx[w_cut] + 1:] *= -3.0                                     # the future turns against the forecast
    h = SkillGate(Q, "x_alpha")
    np.testing.assert_array_equal(h.open[:w_cut + 1], g.open[:w_cut + 1])
    np.testing.assert_allclose(h.ic[:w_cut + 1], g.ic[:w_cut + 1])
    assert not h.open[-1]                                                    # and the gate closes again


def test_closed_gate_removes_the_return_forecast_from_the_policy(panel):
    from portfolio_ranker.panel.policy import FamilyState, Inputs, build_arrays, decide, train_policy
    from portfolio_ranker.panel.skill import SkillGate
    from portfolio_ranker.params import CertifiedConfig
    P = copy.deepcopy(panel)
    P.extra["x_alpha"] = np.random.default_rng(0).normal(size=(P.n_weeks, len(P.tickers))).astype(np.float32)
    stats, weeks, cfg = YearStats(P), np.arange(150, 180), CertifiedConfig(max_epochs=0)
    gate = SkillGate(P, "x_alpha")
    gate.open[:] = False
    T = build_arrays(P, weeks, stats, Inputs(rank=10, alpha_key="x_alpha"), gate=gate)
    model, _ = train_policy(T, (0, 20), cfg, seed=0)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    goals = GOALS[:4]
    closed = decide([model], T, (0, len(weeks)), cfg, FamilyState(goals, P.n_stocks, 1.0))
    T0 = dict(T)
    T0.pop("gate")
    T0["z"] = T["z"].clone()
    T0["z"][..., -1] = 0.0
    zeroed = decide([model], T0, (0, len(weeks)), cfg, FamilyState(goals, P.n_stocks, 1.0))
    for k in closed:
        np.testing.assert_allclose(closed[k], zeroed[k], atol=1e-7)
    T1 = dict(T)
    T1["gate"] = torch.ones_like(T["gate"])
    opened = decide([model], T1, (0, len(weeks)), cfg, FamilyState(goals, P.n_stocks, 1.0))
    assert max(np.abs(opened[k] - closed[k]).max() for k in closed) > 1e-4   # an open gate lets it act


def test_return_targets_are_industry_neutral_and_never_reach_past_their_limit(panel):
    from portfolio_ranker.panel.forecast import LONG, WeekTensors, return_targets
    P = copy.deepcopy(panel)
    P.extra["sic2"] = np.arange(len(P.tickers)) % 3                          # three industries
    w = 200
    y, ends = return_targets(P, w)
    t = P.dec_idx[w]
    assert ends.tolist() == [t + P.hold_len(w), t + LONG]
    for g in range(3):
        m = P.extra["sic2"][P.univ[w]] == g
        assert abs(y[:, m].mean(1)).max() < 1e-5
    assert return_targets(P, P.n_weeks - 1)[1][1] == -1                      # 20 days run past the panel
    # labels allowed up to a limit day do not change when every later return does
    limit = int(P.dec_idx[220])
    Q = copy.deepcopy(P)
    Q.ret[limit + 1:] *= -3.0
    Q.spy_ret[limit + 1:] *= -3.0
    data = WeekTensors(P, False, False, "cpu")
    weeks = np.arange(205, 220)
    ok = data.label_ok(weeks, limit).numpy().astype(bool)
    assert ok[:, 0].all() and not ok[-3:, 1].any() and ok[0, 1]              # 4-week labels near the end: masked
    for i, v in enumerate(weeks):
        a, b = return_targets(P, v)[0], return_targets(Q, v)[0]
        for k in range(2):
            if ok[i, k]:
                np.testing.assert_allclose(a[k], b[k], err_msg=f"week {v} head {k}")


@pytest.mark.slow
def test_panel_run_end_to_end(tmp_path):
    from portfolio_ranker.panel.config import OURS_SIMPLE
    from portfolio_ranker.panel.run import main
    metrics = main(["--model_dir", str(tmp_path), "--synthetic", "--threads", "1"])
    for f in ["params.json", "train_val.log", "evaluate_val.log", "metrics_val.json", "val/summary.md",
              "val/ce_by_goal.csv", "val/vs_ours.csv", "val/consistency.csv", "val/run.json", "val/train_run.json"]:
        assert (tmp_path / f).exists(), f
    ce = pd.read_csv(tmp_path / "val" / "ce_by_goal.csv", index_col=0)
    assert OURS_SIMPLE in ce.index and np.isfinite(ce.to_numpy()).all()
    cons = pd.read_csv(tmp_path / "val" / "consistency.csv").set_index("strategy")
    assert cons.loc[OURS_SIMPLE, "any"] == 0.0
    assert metrics[f"avg_CE_pct/{OURS_SIMPLE}"] == pytest.approx(100 * ce.loc[OURS_SIMPLE, "average"])


@pytest.mark.slow
def test_panel_train_then_evaluate_with_saved_models(tmp_path):
    """train.py saves the learned models per year; evaluate.py reloads them (twice: same tables); the test split
    runs once."""
    from portfolio_ranker.cli import evaluate, train
    from portfolio_ranker.panel.params import (
        PanelDataParams,
        PanelExperimentParams,
        PanelPublishedParams,
        PanelRankerParams,
    )
    PanelExperimentParams(data=PanelDataParams(synthetic=True),
                          ranker=PanelRankerParams(ablations=True, seeds=1, wf_folds=1, wf_epochs=1),
                          published=PanelPublishedParams(seeds=1, epochs=20)).save(tmp_path / "params.json")
    flags = ["--model_dir", str(tmp_path), "--threads", "1"]
    train.main(flags)
    assert (tmp_path / "checkpoints" / "2015" / "index.json").exists()
    evaluate.main(flags)
    first = pd.read_csv(tmp_path / "val" / "per_goal.csv")
    evaluate.main(flags)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "val" / "per_goal.csv"), first)
    assert "Learned ranker v2 (tilt, exposure and band heads trained)" in set(first.strategy)
    assert {"DeepPPP + cash", "Simple, without the loss-limit controller"} <= set(first.strategy)
    train.main([*flags, "--split", "test"])
    evaluate.main([*flags, "--split", "test"])
    with pytest.raises(SystemExit, match="once"):
        evaluate.main([*flags, "--split", "test"])


def test_news_build_keeps_panel_tickers_and_assigns_news_to_the_next_trading_day(tmp_path):
    pytest.importorskip("pyarrow")
    from portfolio_ranker.panel.news_build import aggregate, extract
    csv = tmp_path / "news.csv"
    dates = ["2020-01-03 00:00:00 UTC", "2020-01-04", "2020-01-04", "2020-01-06"]
    pd.DataFrame({"Unnamed: 0": [1, 2, 3, 4], "Date": dates,
                  "Article_title": ["up", "down", "down", "other"], "Stock_symbol": ["aaa", "AAA", "AAA", "ZZZ"]}
                 ).to_csv(csv, index=False)
    news = extract(csv, {"AAA"}, tmp_path / "h.parquet")
    assert set(news["ticker"]) == {"AAA"} and len(news) == 2                  # duplicate and ZZZ dropped
    days = pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"])
    scores = pd.DataFrame({"title": ["up", "down"], "p_pos": [0.9, 0.1], "p_neg": [0.05, 0.8]})
    aggregate(news, scores, days, np.array(["AAA", "BBB"]), tmp_path / "news.npz")
    z = np.load(tmp_path / "news.npz", allow_pickle=True)
    assert z["has"][:, 0].tolist() == [0, 0, 1, 0]          # Friday's and Saturday's news both count from Monday
    assert z["sent"][2, 0] == pytest.approx(((0.9 - 0.05) + (0.1 - 0.8)) / 2)
    assert z["has"][:, 1].sum() == 0 and list(z["tickers"]) == ["AAA", "BBB"]
