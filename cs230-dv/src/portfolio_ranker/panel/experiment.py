"""Rolling-origin experiment on the panel (stage 2). For each evaluation year: train on everything before the year
(and select walk-forward on earlier years, for learned policies), decide that year's weeks. Holdings, the loss-limit
controller and every baseline's path run continuously across years, as a deployed system would (retrained every
January).

  val   2015-01 .. 2020-06 (about 285 weeks), the development period
  test  2021-01 .. 2023-11, once, after freezing everything (experiments/PREREGISTERED.md)

  prepare(params, split, runtime)        panel, features, forecasts, the policy arrays of each variant
  train(setup, params, model_dir)        learned variants and DeepPPP, per year -> checkpoints/<year>/
  evaluate(setup, params, model_dir)     decisions, backtests of every strategy on the same weeks, tables

Ours (ranker.ours = "simple", the default): the GRU risk forecast, one shared cost-aware Markowitz mix, and a
Merton share per investor, with no-trade bands and the loss-limit controller (panel/simple.py); nothing trained
beyond the forecaster. Ablations: HAR or Ledoit-Wolf risk instead of the GRU, no bands, no controller, and the
learned certified ranker v2 on the same inputs. ranker.ours = "learned" reproduces the v2 experiments (the
certified ranker v2 with its return forecast behind the skill gate, and its ablations).

Baselines (each investor: gamma = 3, 9, 18, 35, unseen 5 and 26, loss-averse 9 with kappa = 0.1): cash; SPY + cash;
Markowitz (cost-aware) with Ledoit-Wolf / HAR / deep risk (the reference: the strongest baseline); with
data.use_return_forecast also + deep returns scaled by last year's IC and + deep returns behind the skill gate
(panel/skill.py); DeepPPP as published and + cash, trained per investor on the same features.
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, astuple, dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..goals import Goal
from ..params import CertifiedConfig
from . import checkpoints as ckpt
from .backtest import backtest, cost_vector
from .baselines import YearStats, covariance, markowitz_policy, spy_cash_weights
from .config import COST, EVAL_GOALS, OURS_LEARNED, OURS_SIMPLE, SPLITS, data_root, resolve
from .data import Panel, load_panel, synthetic_panel
from .features import load_earnings, load_forecasts, load_news
from .forecast import har_forecasts
from .params import PanelExperimentParams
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
from .reporting import Tables, build_tables, headline_metrics, summary_lines, write_tables
from .simple import MertonShare
from .skill import SkillGate

log = logging.getLogger(__name__)
DEEP_PPP = {"DeepPPP (Simon et al. 2025), as published": False, "DeepPPP + cash": True}   # label -> cash head


@dataclass
class Runtime:
    """Choices that do not change the results: where the data is, the torch device, CPU threads and processes."""
    data_root: Path | None = None
    device: str = "cpu"
    threads: int = 8
    workers: int = 1


@dataclass(frozen=True)
class Variant:
    """One policy row of the results.
    kind "simple": the closed-form policy (panel/simple.py), nothing to train; "trained": the certified ranker v2,
    selected walk-forward and trained every year; "untrained": its zero-initialized structure (the same numbers
    as "simple", kept to reproduce the v2 tables). overrides: CertifiedConfig changes (e.g. no bands)."""
    inputs: Inputs
    kind: str
    overrides: tuple[tuple[str, object], ...] = ()

    @property
    def learned(self) -> bool:
        return self.kind != "simple"


@dataclass
class Setup:
    """Everything train() and evaluate() share; built once by prepare()."""
    split: str
    P: Panel
    stats: YearStats
    gate: SkillGate | None
    deep: bool                                     # a deep risk forecast is loaded
    alpha: bool                                    # ... and its return forecast is used
    years: list[tuple[int, str | None]]
    eval_by_year: dict[int, np.ndarray]
    all_eval: np.ndarray
    ours: str                                      # the name of our policy's row
    variants: dict[str, Variant]
    arrays: dict[str, dict]
    cfg: CertifiedConfig
    risk_key: str
    inputs: list[Path] = field(default_factory=list)   # data files read (for the manifest's fingerprint)


def year_weeks(P: Panel, year: int, end: str | None) -> np.ndarray:
    """Decision weeks of an evaluation year (the last one's holding may end in the next year: it is evaluated,
    and later years' models never train on it); with `end`, only weeks whose holding ends by then."""
    if end is not None:
        return P.weeks_between(f"{year}-01-01", end)
    return np.array([w for w in range(P.n_weeks) if P.date(w).year == year], dtype=int)


def simple_variants(full: Inputs, ablations: bool, deep: bool) -> dict[str, Variant]:
    """Ours = the simple policy. Ablations: which risk forecast builds the mix and the share, the no-trade bands,
    the loss-limit controller, and the learned certified ranker v2 on the same inputs."""
    variants = {OURS_SIMPLE: Variant(full, "simple")}
    if ablations:
        if deep:
            variants["Simple, HAR risk instead of the GRU"] = Variant(replace(full, sigma_key="har_sigma"), "simple")
        variants["Simple, Ledoit-Wolf risk (no forecast)"] = Variant(replace(full, sigma_key=None), "simple")
        variants["Simple, without no-trade bands"] = Variant(full, "simple", (("use_band", False),))
        variants["Simple, without the loss-limit controller"] = Variant(full, "simple", (("use_controller", False),))
        variants["Learned ranker v2 (tilt, exposure and band heads trained)"] = Variant(full, "trained")
    return variants


def learned_variants(full: Inputs, ablations: bool, alpha: bool, news: bool, earnings: bool) -> dict[str, Variant]:
    """Ours = the certified ranker v2 (the v2 experiments), with the v2 ablations."""
    variants = {OURS_LEARNED: Variant(full, "trained")}
    if ablations:
        variants["Certified, untrained (structure only)"] = Variant(full, "untrained")
        if alpha:
            variants["Certified, return forecast without the skill gate"] = Variant(replace(full, gate=False),
                                                                                    "trained")
        if news:
            variants["Certified, without news"] = Variant(replace(full, use_news=False), "trained")
        if earnings:
            variants["Certified, without earnings"] = Variant(replace(full, use_earnings=False), "trained")
        if alpha:
            variants["Certified, HAR risk, no return forecast"] = Variant(replace(full, sigma_key="har_sigma",
                                                                                  alpha_key=None), "trained")
        variants["Certified, v1 inputs (price only, Ledoit-Wolf)"] = Variant(Inputs(), "trained")
    return variants


def prepare(params: PanelExperimentParams, split: str, runtime: Runtime) -> Setup:
    torch.set_num_threads(runtime.threads)
    d = params.data
    root = data_root(runtime.data_root)
    paths = {k: resolve(getattr(d, k), root) for k in ("panel", "news", "earnings", "forecasts", "har")}
    P = synthetic_panel() if d.synthetic else load_panel(paths["panel"], d.top_n)
    if paths["news"]:
        load_news(P, paths["news"])
    if paths["earnings"]:
        load_earnings(P, paths["earnings"])
    if paths["har"]:
        load_forecasts(P, paths["har"], "har")
    else:
        P.extra["har_sigma"] = har_forecasts(P)
    deep = paths["forecasts"] is not None
    if deep:
        load_forecasts(P, paths["forecasts"], "deep")
    alpha = deep and d.use_return_forecast
    if alpha and "deep_alpha" not in P.extra:
        raise ValueError(f"data.use_return_forecast is set but {paths['forecasts']} holds no return forecast")
    stats = YearStats(P)
    gate = SkillGate(P, "deep_alpha") if alpha else None
    news, earnings = bool(paths["news"]), bool(paths["earnings"])
    log.info("panel: %d stocks a week, %d weeks; news %s, earnings %s, deep risk forecast %s, return forecast %s",
             P.n_stocks, P.n_weeks, news, earnings, deep, alpha)

    years = SPLITS[split]
    eval_by_year = {y: year_weeks(P, y, end) for y, end in years}
    all_eval = np.concatenate(list(eval_by_year.values()))
    risk_key = "deep_sigma" if deep else "har_sigma"
    full = Inputs(news, earnings, risk_key, "deep_alpha" if alpha else None)
    if params.ranker.ours == "simple":
        ours, variants = OURS_SIMPLE, simple_variants(full, params.ranker.ablations, deep)
    else:
        ours, variants = OURS_LEARNED, learned_variants(full, params.ranker.ablations, alpha, news, earnings)

    # weeks with every forecast available; the policies (and DeepPPP) start there
    keys = ["har_sigma"] + (["deep_sigma"] if deep else []) + (["deep_alpha"] if alpha else [])
    ok = [all(np.isfinite(P.extra[k][w, P.univ[w]]).all() for k in keys) for w in range(P.n_weeks)]
    start_w = int(np.argmax(ok))
    arr_weeks = np.arange(start_w, int(all_eval.max()) + 1)
    log.info("policy arrays: weeks from %s (first week with every forecast) to %s", P.date(start_w).date(),
             P.date(arr_weeks[-1]).date())

    cfg = params.ranker.certified_config()
    bases, built, arrays = {}, {}, {}
    for name, v in variants.items():
        inp = v.inputs
        if inp.sigma_key not in bases:
            t0 = time.time()
            bases[inp.sigma_key] = base_path(P, arr_weeks, stats, inp.sigma_key, inp.rank)
            log.info("base path (%s risk) built in %.0fs", inp.sigma_key or "Ledoit-Wolf", time.time() - t0)
        key = astuple(inp)                         # variants with the same inputs share their (read-only) arrays
        if key not in built:
            built[key] = build_arrays(P, arr_weeks, stats, inp, device=runtime.device, base=bases[inp.sigma_key],
                                      gate=gate)
        arrays[name] = built[key]
    log.info("stock features: %s", {n: int(T["z"].shape[2]) for n, T in arrays.items()})
    inputs = [p for k, p in paths.items() if p is not None and not (k == "panel" and d.synthetic)]
    return Setup(split, P, stats, gate, deep, alpha, years, eval_by_year, all_eval, ours, variants, arrays, cfg,
                 risk_key, inputs)


# ---------------------------------------------------------------- training

def train(s: Setup, params: PanelExperimentParams, model_dir: Path) -> None:
    """Per evaluation year: walk-forward selection, then the final models of every learned variant and the DeepPPP
    networks, saved in checkpoints/<year>/ (the simple policy has nothing to train). Writes
    <split>/ranker_choices.csv and, when anything was selected, <split>/ranker_selection.csv."""
    out = Path(model_dir) / s.split
    out.mkdir(parents=True, exist_ok=True)
    rp, seed0 = params.ranker, params.seed
    selection, choices = [], []
    for y, _ in s.years:
        ckpt.clear_year(model_dir, y)
        fit = (0, positions(s.arrays[s.ours], s.P.weeks_between(s.P.date(0), f"{y - 1}-12-31"))[1])
        for name, v in s.variants.items():
            if not v.learned:
                choices.append(dict(year=y, variant=name, candidate="closed form", epochs=0))
                continue
            T = s.arrays[name]
            t0 = time.time()
            if v.kind == "trained":
                cand, epochs, table = walk_forward(T, s.P, y, s.cfg, rp.candidates, rp.wf_folds, rp.wf_epochs,
                                                   rp.wf_seeds, seed=seed0)
                selection.append(table.assign(variant=name))
                overrides = rp.candidates[cand]
                seeds = list(range(seed0, seed0 + rp.seeds))
            else:
                cand, epochs, overrides, seeds = "untrained", 0, {}, [seed0]
            c = replace(s.cfg, **overrides, max_epochs=epochs)
            models = [train_policy(T, fit, c, k)[0] for k in seeds]
            ckpt.save_ranker(model_dir, y, name, models, seeds, cand, epochs, overrides)
            choices.append(dict(year=y, variant=name, candidate=cand, epochs=epochs))
            log.info("[%d] %s: %s, %d epochs (%.0fs)", y, name, cand, epochs, time.time() - t0)

    # DeepPPP, per investor, retrained every year (early stopping on the previous year)
    if params.published.enabled:
        T = s.arrays[s.ours]
        seeds = list(range(seed0, seed0 + params.published.seeds))
        for label, cash in DEEP_PPP.items():
            for y, _ in s.years:
                fit = (0, positions(T, s.P.weeks_between(s.P.date(0), f"{y - 2}-12-31"))[1])
                dev = positions(T, s.P.year_weeks(y - 1))
                for g in EVAL_GOALS:
                    nets = [train_deep_ppp(T, fit, dev, g, k, cash, params.published.epochs) for k in seeds]
                    ckpt.save_deep_ppp(model_dir, y, label, g.name, nets, seeds)
                log.info("[%d] %s trained", y, label)

    pd.DataFrame(choices).to_csv(out / "ranker_choices.csv", index=False)
    if selection:
        pd.concat(selection, ignore_index=True).to_csv(out / "ranker_selection.csv", index=False)


# ---------------------------------------------------------------- baselines that need no training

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


# ---------------------------------------------------------------- evaluation

def evaluate(s: Setup, params: PanelExperimentParams, model_dir: Path, workers: int = 1,
             device: str = "cpu") -> tuple[Tables, dict]:
    """Decide every evaluation week with the saved models, backtest every strategy and investor on the same
    weeks, and write the tables to <model_dir>/<split>/. Returns the tables and the headline metrics."""
    P = s.P
    # ---- our policy and its ablations, year by year (holdings and controller carried across years)
    weights: dict[str, dict] = {n: {} for n in s.variants}
    states = {n: FamilyState(EVAL_GOALS, P.n_stocks, s.cfg.controller_eta, device) for n in s.variants}
    for y, _ in s.years:
        rng_eval = positions(s.arrays[s.ours], s.eval_by_year[y])
        for name, v in s.variants.items():
            if v.learned:
                models, c = ckpt.load_ranker(model_dir, y, name, s.cfg, device)
            else:
                models, c = [MertonShare().to(device)], replace(s.cfg, **dict(v.overrides))
            weights[name].update(decide(models, s.arrays[name], rng_eval, c, states[name]))

    # ---- DeepPPP
    ppp: dict[str, dict] = {}
    if params.published.enabled:
        T = s.arrays[s.ours]
        for label in DEEP_PPP:
            ppp[label] = {}
            for y, _ in s.years:
                lo, hi = positions(T, s.eval_by_year[y])
                for g in EVAL_GOALS:
                    nets = ckpt.load_deep_ppp(model_dir, y, label, g.name, device)
                    for k in range(lo, hi):
                        ppp[label][(g.name, int(T["weeks"][k]))] = deep_ppp_weights(nets, T, k)

    # ---- backtests on the same weeks for every strategy and investor
    costs = cost_vector(P, COST, params.data.illiquid_cost)
    frames, records = [], {}
    markowitz = {"Markowitz, Ledoit-Wolf (milestone plug-in)": (None, None, False),
                 "Markowitz + HAR risk": ("har_sigma", None, False)}
    if s.deep:
        markowitz["Markowitz + deep risk"] = ("deep_sigma", None, False)
    if s.alpha:
        markowitz["Markowitz + deep risk + deep returns"] = ("deep_sigma", "deep_alpha", False)
        markowitz["Markowitz + deep risk + gated deep returns"] = ("deep_sigma", "deep_alpha", True)
    # The primary opponent: on the 2015-2020 previews (1 seed, 500 and 1000 stocks) adding the deep return
    # forecast made Markowitz worse (turnover), so the stronger "deep risk" version is the one to beat.
    reference = "Markowitz + deep risk" if s.deep else "Markowitz + HAR risk"
    t0 = time.time()
    mk = markowitz_backtests(P, s.stats, costs, s.all_eval, markowitz, workers, s.gate)
    log.info("Markowitz backtests: %d runs in %.0fs", len(mk), time.time() - t0)
    for g in EVAL_GOALS:
        frames.append(backtest(P, s.all_eval, lambda w, h, goal: np.zeros(P.n_stocks), g, "All cash", costs))
        frames.append(spy_cash_backtest(P, s.all_eval, g, s.stats))
        for name, gname, df, r in mk:
            if gname == g.name:
                frames.append(df)
                records.setdefault(name, {}).update({(gname, w): x for w, x in r.items()})
        for name, W in {**weights, **ppp}.items():
            r = {}
            frames.append(backtest(P, s.all_eval, lambda w, h, goal, W=W: W[(goal.name, w)], g, name, costs,
                                   record=r))
            records.setdefault(name, {}).update({(g.name, w): x for w, x in r.items()})
        log.info("backtests done for %s", g.name)
    weekly = pd.concat(frames, ignore_index=True)

    # ---- tables
    cov_cache = {}

    def var_fn(w, x):
        if w not in cov_cache:
            cov_cache[w] = covariance(P, w, s.risk_key)
        A, b = cov_cache[w]
        return float(((A @ x) ** 2).sum() + ((b * x) ** 2).sum())

    t = build_tables(weekly, records, EVAL_GOALS, reference, s.ours, var_fn)
    gate_table, first_date = None, P.date(int(s.all_eval.min()))
    if s.gate is not None:
        gate_table = s.gate.table()
        gate_table = gate_table[gate_table["date"] <= P.date(int(s.all_eval.max()))]   # nothing past evaluated weeks
    period = "test" if s.split == "test" else "development"
    title = (f"# Panel results ({period}: {P.date(s.all_eval[0]).date()} to {P.date(s.all_eval[-1]).date()}, "
             f"{len(s.all_eval)} weeks, {P.n_stocks} stocks)")
    lines = summary_lines(t, title, gate_table, s.gate.level if s.gate is not None else None, first_date)
    write_tables(Path(model_dir) / s.split, t, gate_table, lines)
    log.info("\n%s", "\n".join(lines))
    return t, headline_metrics(t, gate_table, first_date)


def manifest_extra(s: Setup) -> dict:
    """Run facts recorded in the manifest next to the results."""
    return dict(certified_config=asdict(s.cfg), years=s.years, weeks=len(s.all_eval), stocks=s.P.n_stocks,
                ours=s.ours, variants={n: v.kind for n, v in s.variants.items()}, deep_risk_forecast=s.deep,
                return_forecast=s.alpha)
