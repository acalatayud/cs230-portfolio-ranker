"""Rolling-origin evaluation on the panel: for each evaluation year, select (walk-forward on earlier years), train
on everything before the year, decide that year's weeks; holdings, the loss-limit controller and every baseline's
path run continuously across years, as a deployed system would (retrained every January).

  development  2015-01 .. 2020-06 (about 285 weeks; the old protocol used the 76-77 weeks of 2019-01 .. 2020-06)
  test         2021-01 .. 2023-11, once, after freezing everything (--test; refuses to overwrite)

Strategies (each investor: gamma = 3, 9, 18, 35, unseen 5 and 26, loss-averse 9 with kappa = 0.1):
  cash; SPY + cash; Markowitz (cost-aware) with Ledoit-Wolf / HAR / deep risk (the reference: the strongest
  baseline on the development previews), + deep returns scaled by last year's IC, and + deep returns behind the
  skill gate (panel/skill.py); DeepPPP as published and + cash, trained per investor on the same features; the
  certified ranker v2 (ours, return forecast behind the skill gate) and its ablations (untrained structure,
  without the skill gate, without news, without earnings, HAR instead of deep risk, v1 inputs).

  python -m portfolio_ranker.panel.run OUT_DIR --panel ../data/processed/panel/panel_1000.npz --top-n 500 \\
      --news ../data/processed/panel/news.npz --earnings ../data/processed/earnings \\
      --forecasts ../data/processed/forecasts/deep_price_news_earn.npz --har ../data/processed/forecasts/har.npz
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..goals import EXTRA_GOALS, GOALS, Goal
from ..params import CertifiedConfig
from .backtest import COST, backtest, block_bootstrap_diff, consistency_violations, cost_vector, holm, summarize
from .baselines import YearStats, covariance, markowitz_policy, spy_cash_weights
from .data import Panel, load_panel, synthetic_panel
from .features import load_earnings, load_forecasts, load_news
from .forecast import har_forecasts
from .skill import SkillGate
from .policy import (
    FamilyState,
    Inputs,
    base_path,
    build_arrays,
    decide,
    deep_ppp_weights,
    positions,
    train_deep_ppp,
    train_policy,
    walk_forward,
)

log = logging.getLogger(__name__)
EVAL_GOALS = [g for g in GOALS if not g.excluded] + EXTRA_GOALS     # no sector tags on the panel: no ESG investor
OURS = "Certified ranker v2 (ours)"
CANDIDATES = {"learned": {}, "learned + risk-miss rule": {"miss_rule": 0.5}}


def eval_years(test: bool):
    return [(2021, None), (2022, None), (2023, None)] if test else \
        [(2015, None), (2016, None), (2017, None), (2018, None), (2019, None), (2020, "2020-06-30")]


def year_weeks(P: Panel, year: int, end: str | None) -> np.ndarray:
    """Decision weeks of an evaluation year (the last one's holding may end in the next year: it is evaluated,
    and later years' models never train on it); with `end`, only weeks whose holding ends by then."""
    if end is not None:
        return P.weeks_between(f"{year}-01-01", end)
    return np.array([w for w in range(P.n_weeks) if P.date(w).year == year], dtype=int)


def spy_cash_backtest(P: Panel, weeks, goal: Goal, stats: YearStats) -> pd.DataFrame:
    """SPY + cash with the equity share min(1, ratio / gamma) (ratio from earlier years), rebalanced weekly."""
    rows, held = [], 0.0
    for w in weeks:
        share = spy_cash_weights(stats, w, goal.risk_aversion)
        t, n = P.dec_idx[w], P.hold_len(w)
        spy, rf = P.spy_ret[t + 1:t + 1 + n], P.rf[t + 1:t + 1 + n]
        turnover = abs(share - held)
        tc = COST * turnover
        v, c = share * np.cumprod(1 + spy), (1 - share) * np.cumprod(1 + rf)
        tot = v + c
        R = tot / np.concatenate([[1.0], tot[:-1]]) - 1
        held = float(v[-1] / tot[-1])
        U = R.sum() - goal.risk_aversion / 2 * (R ** 2).sum() - goal.loss_aversion * np.maximum(-R, 0).sum() - tc
        Rw = float(np.prod(1 + R) - 1 - tc)
        rows.append(dict(week=int(w), date=P.date(w), R=Rw, U=float(U), rf=float(np.prod(1 + rf) - 1),
                         turnover=turnover, invested=share, n_pos=1, breach=bool(Rw < -goal.weekly_loss_limit)))
    df = pd.DataFrame(rows)
    df["strategy"], df["goal"] = "SPY + cash", goal.name
    return df


_SHARED: dict = {}                       # panel and settings for the worker processes (shared by fork)


def _markowitz_job(job):
    name, sk, ak, gated, gi = job
    P, stats, costs, weeks = (_SHARED[k] for k in ("P", "stats", "costs", "weeks"))
    g = EVAL_GOALS[gi]
    rec: dict = {}
    gate = _SHARED.get("gate") if gated else None
    df = backtest(P, weeks, markowitz_policy(P, stats, g.risk_aversion, COST, sk, ak, gate), g, name, costs,
                  record=rec)
    return name, g.name, df, rec


def _init_worker(shared: dict) -> None:
    torch.set_num_threads(1)
    _SHARED.update(shared)


def markowitz_backtests(P, stats, costs, weeks, variants: dict, workers: int, gate=None):
    """Every Markowitz variant x investor, in parallel worker processes.

    Linux: fork (the panel is shared without copying). macOS and Windows: spawn, because forking after PyTorch has
    started its threads deadlocks there. Spawned workers get a copy of the panel without the daily news and
    earnings arrays, which the Markowitz baselines never read (only the weekly *_sigma / *_alpha forecasts)."""
    import copy
    import multiprocessing as mp
    import sys
    from dataclasses import replace as dc_replace
    jobs = [(name, sk, ak, gated, gi) for name, (sk, ak, gated) in variants.items()
            for gi in range(len(EVAL_GOALS))]
    if workers <= 1:
        _SHARED.update(P=P, stats=stats, costs=costs, weeks=weeks, gate=gate)
        return [_markowitz_job(j) for j in jobs]
    if sys.platform.startswith("linux"):
        _SHARED.update(P=P, stats=stats, costs=costs, weeks=weeks, gate=gate)
        with mp.get_context("fork").Pool(workers) as pool:
            return pool.map(_markowitz_job, jobs, chunksize=1)
    slim = dc_replace(P, extra={k: v for k, v in P.extra.items() if k.endswith(("_sigma", "_alpha"))})
    slim_stats = copy.copy(stats)
    slim_stats.P = slim
    shared = dict(P=slim, stats=slim_stats, costs=costs, weeks=weeks, gate=gate)
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(shared,)) as pool:
        return pool.map(_markowitz_job, jobs, chunksize=1)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--panel", type=Path, default=Path("../data/processed/panel/panel_1000.npz"))
    ap.add_argument("--top-n", type=int, default=None, help="keep the N most traded stocks each week (500)")
    ap.add_argument("--news", type=Path, default=None)
    ap.add_argument("--earnings", type=Path, default=None, help="directory with announcements.csv / sue.csv")
    ap.add_argument("--forecasts", type=Path, default=None, help="deep forecasts (panel/forecast.py)")
    ap.add_argument("--har", type=Path, default=None, help="HAR forecasts (computed here if omitted)")
    ap.add_argument("--test", action="store_true", help="the 2021-2023 test years (once)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing test run")
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--no-published", action="store_true", help="skip DeepPPP")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--wf-folds", type=int, default=3, help="years before each evaluation year used to select")
    ap.add_argument("--wf-epochs", type=int, default=8)
    ap.add_argument("--wf-seeds", type=int, default=1)
    ap.add_argument("--illiquid-cost", type=float, default=None,
                    help="cost beyond the 500 most traded stocks (robustness check, e.g. 0.0025)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=8, help="torch CPU threads")
    ap.add_argument("--workers", type=int, default=1, help="processes for the Markowitz backtests")
    ap.add_argument("--published-seeds", type=int, default=3)
    ap.add_argument("--synthetic", action="store_true", help="fake panel: checks the code runs (never report)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(a.threads)
    if a.test and (a.out / "per_goal.csv").exists() and not a.force:
        raise SystemExit(f"{a.out} already holds a test run: the test years are used once (--force overrides)")
    a.out.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(a.out / "run.log", mode="w")
    fh.setFormatter(logging.Formatter("%(message)s"))
    logging.getLogger().addHandler(fh)
    started = time.time()

    P = synthetic_panel() if a.synthetic else load_panel(a.panel, a.top_n)
    if a.news:
        load_news(P, a.news)
    if a.earnings:
        load_earnings(P, a.earnings)
    if a.har:
        load_forecasts(P, a.har, "har")
    else:
        P.extra["har_sigma"] = har_forecasts(P)
    deep = a.forecasts is not None
    if deep:
        load_forecasts(P, a.forecasts, "deep")
    stats = YearStats(P)
    gate = SkillGate(P, "deep_alpha") if deep else None
    log.info("panel: %d stocks a week, %d weeks; news %s, earnings %s, deep forecasts %s", P.n_stocks, P.n_weeks,
             bool(a.news), bool(a.earnings), deep)

    years = eval_years(a.test)
    eval_by_year = {y: year_weeks(P, y, end) for y, end in years}
    all_eval = np.concatenate(list(eval_by_year.values()))
    risk_key = "deep_sigma" if deep else "har_sigma"
    full = Inputs(bool(a.news), bool(a.earnings), risk_key, "deep_alpha" if deep else None)
    variants = {OURS: (full, True)}
    if a.ablations:
        variants["Certified, untrained (structure only)"] = (full, False)
        if deep:
            variants["Certified, return forecast without the skill gate"] = (replace(full, gate=False), True)
        if a.news:
            variants["Certified, without news"] = (replace(full, use_news=False), True)
        if a.earnings:
            variants["Certified, without earnings"] = (replace(full, use_earnings=False), True)
        if deep:
            variants["Certified, HAR risk, no return forecast"] = (replace(full, sigma_key="har_sigma",
                                                                           alpha_key=None), True)
        variants["Certified, v1 inputs (price only, Ledoit-Wolf)"] = (Inputs(), True)

    # weeks with every forecast available; the policies train from there on
    keys = ["har_sigma"] + (["deep_sigma", "deep_alpha"] if deep else [])
    ok = [all(np.isfinite(P.extra[k][w, P.univ[w]]).all() for k in keys) for w in range(P.n_weeks)]
    start_w = int(np.argmax(ok))
    arr_weeks = np.arange(start_w, int(all_eval.max()) + 1)
    log.info("policy arrays: weeks from %s (first week with every forecast) to %s", P.date(start_w).date(),
             P.date(arr_weeks[-1]).date())

    cfg = CertifiedConfig(batch_starts=16, steps_per_epoch=30, rollout_weeks=13, keep_last=True)
    bases, arrays = {}, {}
    for name, (inp, _) in variants.items():
        if inp.sigma_key not in bases:
            t0 = time.time()
            bases[inp.sigma_key] = base_path(P, arr_weeks, stats, inp.sigma_key, inp.rank)
            log.info("base path (%s risk) built in %.0fs", inp.sigma_key or "Ledoit-Wolf", time.time() - t0)
        arrays[name] = build_arrays(P, arr_weeks, stats, inp, device=a.device, base=bases[inp.sigma_key],
                                    gate=gate)
    log.info("stock features: %s", {n: int(T["z"].shape[2]) for n, T in arrays.items()})

    # ---- certified ranker and ablations, year by year
    weights: dict[str, dict] = {n: {} for n in variants}
    states = {n: FamilyState(EVAL_GOALS, P.n_stocks, cfg.controller_eta, a.device) for n in variants}
    selection, choices = [], []
    for y, _ in years:
        rng_eval = positions(arrays[OURS], eval_by_year[y])
        fit = (0, positions(arrays[OURS], P.weeks_between(P.date(0), f"{y - 1}-12-31"))[1])
        for name, (_, trained) in variants.items():
            T = arrays[name]
            t0 = time.time()
            if trained:
                cand, epochs, table = walk_forward(T, P, y, cfg, CANDIDATES, a.wf_folds, a.wf_epochs, a.wf_seeds)
                selection.append(table.assign(variant=name))
                c = replace(cfg, **CANDIDATES[cand], max_epochs=epochs)
                models = [train_policy(T, fit, c, s)[0] for s in range(a.seeds)]
            else:
                cand, epochs, c = "untrained", 0, replace(cfg, max_epochs=0)
                models = [train_policy(T, fit, c, 0)[0]]
            choices.append(dict(year=y, variant=name, candidate=cand, epochs=epochs))
            weights[name].update(decide(models, T, rng_eval, c, states[name]))
            log.info("[%d] %s: %s, %d epochs (%.0fs)", y, name, cand, epochs, time.time() - t0)

    # ---- DeepPPP, per investor, retrained every year (early stopping on the previous year)
    ppp: dict[str, dict] = {}
    if not a.no_published:
        T = arrays[OURS]
        for label, cash in (("DeepPPP (Simon et al. 2025), as published", False), ("DeepPPP + cash", True)):
            ppp[label] = {}
            for y, _ in years:
                fit = (0, positions(T, P.weeks_between(P.date(0), f"{y - 2}-12-31"))[1])
                dev = positions(T, P.year_weeks(y - 1))
                lo, hi = positions(T, eval_by_year[y])
                for g in EVAL_GOALS:
                    nets = [train_deep_ppp(T, fit, dev, g, s, cash) for s in range(a.published_seeds)]
                    for k in range(lo, hi):
                        ppp[label][(g.name, int(T["weeks"][k]))] = deep_ppp_weights(nets, T, k)
                log.info("[%d] %s trained", y, label)

    # ---- backtests on the same weeks for every strategy and investor
    costs = cost_vector(P, COST, a.illiquid_cost)
    frames, records = [], {}
    markowitz = {"Markowitz, Ledoit-Wolf (milestone plug-in)": (None, None, False),
                 "Markowitz + HAR risk": ("har_sigma", None, False)}
    if deep:
        markowitz["Markowitz + deep risk"] = ("deep_sigma", None, False)
        markowitz["Markowitz + deep risk + deep returns"] = ("deep_sigma", "deep_alpha", False)
        markowitz["Markowitz + deep risk + gated deep returns"] = ("deep_sigma", "deep_alpha", True)
    # The primary opponent: on the 2015-2020 previews (1 seed, 500 and 1000 stocks) adding the deep return
    # forecast made Markowitz worse (turnover), so the stronger "deep risk" version is the one to beat.
    reference = "Markowitz + deep risk" if deep else "Markowitz + HAR risk"
    t0 = time.time()
    mk = markowitz_backtests(P, stats, costs, all_eval, markowitz, a.workers, gate)
    log.info("Markowitz backtests: %d runs in %.0fs", len(mk), time.time() - t0)
    for g in EVAL_GOALS:
        frames.append(backtest(P, all_eval, lambda w, h, goal: np.zeros(P.n_stocks), g, "All cash", costs))
        frames.append(spy_cash_backtest(P, all_eval, g, stats))
        for name, gname, df, r in mk:
            if gname == g.name:
                frames.append(df)
                records.setdefault(name, {}).update({(gname, w): x for w, x in r.items()})
        for name, W in {**weights, **ppp}.items():
            r = {}
            frames.append(backtest(P, all_eval, lambda w, h, goal, W=W: W[(goal.name, w)], g, name, costs, record=r))
            records.setdefault(name, {}).update({(g.name, w): x for w, x in r.items()})
        log.info("backtests done for %s", g.name)
    weekly = pd.concat(frames, ignore_index=True)
    weekly["year"] = pd.to_datetime(weekly["date"]).dt.year

    # ---- tables
    per_goal = pd.DataFrame([dict(strategy=s, goal=g, **summarize(df)) for (s, g), df in
                             weekly.groupby(["strategy", "goal"], sort=False)])
    order = list(dict.fromkeys(weekly["strategy"]))
    goal_names = [g.name for g in EVAL_GOALS]
    ce = per_goal.pivot(index="strategy", columns="goal", values="CE").reindex(index=order, columns=goal_names)
    ce["average"] = ce.mean(axis=1)
    by_year = weekly.groupby(["strategy", "year"])["U"].mean().mul(52).unstack().reindex(order)

    def diffs(a_name, b_name):
        rows = []
        for g in goal_names:
            ua = weekly[(weekly.strategy == a_name) & (weekly.goal == g)].sort_values("week")["U"].to_numpy()
            ub = weekly[(weekly.strategy == b_name) & (weekly.goal == g)].sort_values("week")["U"].to_numpy()
            d, lo, hi, p = block_bootstrap_diff(ua, ub)
            rows.append(dict(strategy=a_name, versus=b_name, goal=g, dCE=d, lo=lo, hi=hi, p=p))
        avg_a = weekly[weekly.strategy == a_name].groupby("week")["U"].mean().sort_index().to_numpy()
        avg_b = weekly[weekly.strategy == b_name].groupby("week")["U"].mean().sort_index().to_numpy()
        d, lo, hi, p = block_bootstrap_diff(avg_a, avg_b)
        out = pd.DataFrame(rows)
        out["p_holm"] = holm(out["p"].tolist())
        return pd.concat([out, pd.DataFrame([dict(strategy=a_name, versus=b_name, goal="average", dCE=d, lo=lo, hi=hi,
                                                  p=p, p_holm=np.nan)])], ignore_index=True)

    deltas = pd.concat([diffs(s, reference) for s in order if s != reference], ignore_index=True)
    vs_ours = pd.concat([diffs(OURS, s) for s in order if s != OURS], ignore_index=True)
    cov_cache = {}

    def var_fn(w, x):
        if w not in cov_cache:
            cov_cache[w] = covariance(P, w, risk_key)
        A, b = cov_cache[w]
        return float(((A @ x) ** 2).sum() + ((b * x) ** 2).sum())
    cons = pd.DataFrame([dict(strategy=s, **consistency_violations(records[s], EVAL_GOALS, var_fn))
                         for s in order if s in records])

    weekly.to_csv(a.out / "weekly.csv.gz", index=False)
    per_goal.to_csv(a.out / "per_goal.csv", index=False)
    ce.to_csv(a.out / "ce_by_goal.csv")
    by_year.to_csv(a.out / "ce_by_year.csv")
    deltas.to_csv(a.out / "deltas.csv", index=False)
    vs_ours.to_csv(a.out / "vs_ours.csv", index=False)
    cons.to_csv(a.out / "consistency.csv", index=False)
    pd.DataFrame(choices).to_csv(a.out / "ranker_choices.csv", index=False)
    if selection:
        pd.concat(selection, ignore_index=True).to_csv(a.out / "ranker_selection.csv", index=False)
    pct = lambda v: f"{100 * v:+.1f}"                                          # noqa: E731
    lines = [f"# Panel results ({'test' if a.test else 'development'}: "
             f"{P.date(all_eval[0]).date()} to {P.date(all_eval[-1]).date()}, {len(all_eval)} weeks, "
             f"{P.n_stocks} stocks)", "", "CE in %/yr (52 x mean weekly U); reference: " + reference, "",
             "| Strategy | " + " | ".join(goal_names) + " | Average |", "|---" * (len(goal_names) + 2) + "|"]
    for s in order:
        lines.append(f"| {s} | " + " | ".join(pct(v) for v in ce.loc[s]) + " |")
    lines += ["", "Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):", ""]
    for s in order:
        if s == OURS:
            continue
        r = vs_ours[(vs_ours.versus == s) & (vs_ours.goal == "average")].iloc[0]
        lines.append(f"- vs {s}: {pct(r.dCE)} [{pct(r.lo)}, {pct(r.hi)}] on average")
    lines += ["", "Consistency violations (share of ordered investor pairs x weeks):", ""]
    lines += [f"- {r.strategy}: stock {100 * r.stock:.1f}%, variance {100 * r.variance:.1f}%"
              for r in cons.itertuples()]
    if gate is not None:
        g_tab = gate.table()
        g_tab = g_tab[g_tab["date"] <= P.date(int(all_eval.max()))]          # nothing past the evaluated weeks
        g_tab.to_csv(a.out / "skill_gate.csv", index=False)
        ev = g_tab[g_tab["date"] >= P.date(int(all_eval.min()))]
        by_year = ev.groupby(ev["date"].dt.year)["open"].mean()
        lines += ["", f"Skill gate on the return forecast (open when the test rejects 'no skill' at "
                      f"{gate.level:.0%}): share of weeks open by year: "
                  + ", ".join(f"{y} {100 * v:.0f}%" for y, v in by_year.items())]
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    manifest = dict(args={k: str(v) for k, v in vars(a).items()}, config=asdict(cfg), git_commit=git_commit(),
                    reference=reference, years=years, weeks=len(all_eval), stocks=P.n_stocks,
                    runtime_s=round(time.time() - started), synthetic=a.synthetic)
    (a.out / "run.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    log.info("\n%s\nSaved to %s (%.0f min)", "\n".join(lines), a.out, (time.time() - started) / 60)
    if a.synthetic:
        log.info("NOTE: synthetic panel. These numbers only show the code runs; never report them.")


if __name__ == "__main__":
    main()
