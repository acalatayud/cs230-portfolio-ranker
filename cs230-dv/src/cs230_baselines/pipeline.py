"""The experiment as steps, run in order by cli.main: prepare_data, fit_risk_model,
fit_return_models, build_strategies, fit_ranker (optional), run_backtests, compare.
Models are fit on train, selected on dev (2018) and refit on all pre-eval weeks; the random
train-dev weeks are for diagnostics only; validation/test never feed back into a choice."""
from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .backtest import covariances, simulate
from .config import HORIZON, MARKET, SPLITS
from .evaluation import block_bootstrap_diff, forecast_metrics, metrics, risk_metrics
from .features import (
    MARKET_FEATURES,
    NEWS_FEATURES,
    RISK_FEATURES,
    SEQ_FEATURES,
    TAB_FEATURES,
    build_dataset,
    cross_sectional_rank,
    make_sequences,
    normalize,
    sequence_stats,
)
from .goals import Goal
from .models import (
    GBTForecast,
    LSTMForecast,
    RidgeForecast,
    RiskForecast,
    ZeroForecast,
    cs_zscore,
    ensemble,
    expected_returns,
)
from .strategies import AllCash, BuyAndHold, MeanVariance, RuleBasedRanker, SpyCash, TopKDropout

log = logging.getLogger(__name__)

ENSEMBLE = "Ensemble"
MAIN = "Markowitz + HAR risk (main baseline)"
FIT_SPLITS = ["train", "train_dev", "dev"]
HISTORY = "pretrain"                     # 2005-2009: extra history for the risk model and the ranker only
ZERO = ZeroForecast.name


# 1) data ---------------------------------------------------------------------------------------
@dataclass
class Dataset:
    rows: pd.DataFrame
    daily: pd.DataFrame
    parts: dict[str, pd.DataFrame]
    eval_split: str
    price_cols: list[str]
    news_cols: list[str]
    risk_cols: list[str]
    full: pd.DataFrame = field(init=False)  # all pre-eval weeks

    def __post_init__(self):
        self.full = pd.concat([self.parts[s] for s in FIT_SPLITS], ignore_index=True)

    @property
    def train(self) -> pd.DataFrame:
        return self.parts["train"]

    @property
    def dev(self) -> pd.DataFrame:
        return self.parts["dev"]

    @property
    def ev(self) -> pd.DataFrame:
        return self.parts[self.eval_split]

    @property
    def mu_market(self) -> float:
        """No-skill expected weekly return of a stock (training-period mean)."""
        return float(self.full["fwd_ret"].mean())


def prepare_data(close: pd.DataFrame, volume: pd.DataFrame, fred: pd.DataFrame,
                 sentiment: dict | None, eval_split: str) -> Dataset:
    rows, daily = build_dataset(close, volume, fred, sentiment)
    stock_feats = TAB_FEATURES + (NEWS_FEATURES if sentiment is not None else [])
    rows = cross_sectional_rank(rows, stock_feats)
    rows = normalize(rows, MARKET_FEATURES + RISK_FEATURES)
    price_cols = [f"{c}_cs" for c in TAB_FEATURES] + [f"{c}_z" for c in MARKET_FEATURES]
    ds = Dataset(rows=rows, daily=daily,
                 parts={s: rows[rows["split"] == s].reset_index(drop=True)
                        for s in [HISTORY] + FIT_SPLITS + [eval_split]},
                 eval_split=eval_split, price_cols=price_cols,
                 news_cols=price_cols + [f"{c}_cs" for c in NEWS_FEATURES],
                 risk_cols=[f"{c}_z" for c in RISK_FEATURES])
    log.info("[data] rows per split: %s | stocks: %d | weeks: %d", rows["split"].value_counts().to_dict(),
             rows["ticker"].nunique(), rows["date"].nunique())
    return ds


# 2) risk model ----------------------------------------------------------------------------------
@dataclass
class RiskResult:
    sigma_eval: np.ndarray
    table: pd.DataFrame
    diagnostics: list[dict]


def fit_risk_model(ds: Dataset) -> RiskResult:
    log.info("[risk] HAR risk model")
    risk = RiskForecast(ds.risk_cols).fit(pd.concat([ds.parts[HISTORY], ds.train], ignore_index=True))
    diag = [{"model": risk.name, "split": s, **risk_metrics(ds.parts[s], risk.predict(ds.parts[s]))}
            for s in FIT_SPLITS]
    risk_dev = risk_metrics(ds.dev, risk.predict(ds.dev))
    sigma_ev = risk.fit(pd.concat([ds.parts[HISTORY], ds.full], ignore_index=True)).predict(ds.ev)
    diag.append({"model": risk.name, "split": ds.eval_split, **risk_metrics(ds.ev, sigma_ev)})
    table = pd.DataFrame([
        {"risk_model": risk.name, **{f"dev_{k}": v for k, v in risk_dev.items()},
         **{f"{ds.eval_split}_{k}": v for k, v in risk_metrics(ds.ev, sigma_ev).items()}},
        {"risk_model": "Trailing 20-day vol (reference)",
         **{f"dev_{k}": v for k, v in risk_metrics(ds.dev, ds.dev["vol20"]).items()},
         **{f"{ds.eval_split}_{k}": v for k, v in risk_metrics(ds.ev, ds.ev["vol20"]).items()}},
    ])
    log.info("%s", table.round(4).to_string(index=False))
    return RiskResult(sigma_ev, table, diag)


# 3) return models ---------------------------------------------------------------------------------
@dataclass
class ReturnResult:
    preds: dict[str, dict[str, np.ndarray]]   # preds[model][split]
    dev_ic: dict[str, float]
    table: pd.DataFrame
    diagnostics: list[dict]
    best: str


def fit_return_models(ds: Dataset, use_news: bool = False, use_lstm: bool = True) -> ReturnResult:
    splits = FIT_SPLITS + [ds.eval_split]
    models = [ZeroForecast(), RidgeForecast(ds.price_cols, "Ridge (price)"), GBTForecast(ds.price_cols, "GBT (price)")]
    if use_news:
        models += [RidgeForecast(ds.news_cols, "Ridge (price + news)"), GBTForecast(ds.news_cols, "GBT (price + news)")]
    seqs = {}
    if use_lstm and importlib.util.find_spec("torch"):
        log.info("[lstm] building 60-day windows ...")
        stats = sequence_stats(ds.daily, SPLITS["train"][1])
        seqs = {s: make_sequences(ds.parts[s], ds.daily, stats) for s in splits}
        models.append(LSTMForecast(n_features=len(SEQ_FEATURES)))
    elif use_lstm:
        log.warning("[lstm] torch not installed; skipping the LSTM baseline")

    preds: dict[str, dict[str, np.ndarray]] = {}
    for m in models:
        log.info("[forecast] %s", m.name)
        if isinstance(m, LSTMForecast):
            m.fit(ds.train, seq=seqs["train"], dev_rows=ds.dev, dev_seq=seqs["dev"])
            preds[m.name] = {s: m.predict(ds.parts[s], seq=seqs[s]) for s in splits}
        else:
            m.fit(ds.train)
            preds[m.name] = {s: m.predict(ds.parts[s]) for s in FIT_SPLITS}
            preds[m.name][ds.eval_split] = m.fit(ds.full).predict(ds.ev)
    dev_ic = {n: forecast_metrics(ds.dev, p["dev"])["rank_IC"] for n, p in preds.items()}

    # ensemble of models with positive dev IC (all if none)
    skilled = [n for n in preds if n != ZERO]
    members = [n for n in skilled if dev_ic[n] > 0] or skilled
    if len(members) > 1:
        preds[ENSEMBLE] = {s: ensemble(ds.parts[s]["date"], [preds[n][s] for n in members]) for s in splits}
        dev_ic[ENSEMBLE] = forecast_metrics(ds.dev, preds[ENSEMBLE]["dev"])["rank_IC"]
        log.info("[forecast] %s of: %s", ENSEMBLE, ", ".join(members))

    diag = [{"model": n, "split": s, **forecast_metrics(ds.parts[s], p[s])}
            for n, p in preds.items() if n != ZERO for s in splits]
    table = pd.DataFrame([{"forecaster": n,
                           **{f"dev_{k}": v for k, v in forecast_metrics(ds.dev, p["dev"]).items()},
                           **{f"{ds.eval_split}_{k}": v for k, v in forecast_metrics(ds.ev, p[ds.eval_split]).items()}}
                          for n, p in preds.items()])
    best = table.loc[table["forecaster"] != ZERO].set_index("forecaster")["dev_rank_IC"].idxmax()
    log.info("%s", table.round(4).to_string(index=False))
    log.info("[forecast] best on dev: %s (IC %.4f)", best, dev_ic[best])
    return ReturnResult(preds, dev_ic, table, diag, best)


def diagnostics_table(risk: RiskResult, returns: ReturnResult, eval_split: str) -> pd.DataFrame:
    """Every model on train / train-dev / dev / eval."""
    diag = pd.DataFrame(risk.diagnostics + returns.diagnostics)
    ic = diag.assign(IC=diag["rank_IC"].fillna(diag["vol_rank_IC"]))
    log.info("\n[diagnostics] rank IC (return models) / vol rank IC (risk model) by split:\n%s",
             ic.pivot(index="model", columns="split", values="IC")[FIT_SPLITS + [eval_split]].round(4).to_string())
    return diag


# 4) strategies -----------------------------------------------------------------------------------
def spy_ratio(close: pd.DataFrame, rf: pd.Series, train_dates) -> float:
    """SPY excess return / sum of squared daily returns (training weeks); share = min(1, ratio / gamma)."""
    r = close[MARKET].sort_index().ffill().pct_change()
    pos = pd.Series(np.arange(len(r)), index=r.index)
    ex, v = [], []
    for d in train_dates:
        p = pos[d]
        s, f = r.iloc[p + 1:p + 1 + HORIZON].to_numpy(), rf.iloc[p + 1:p + 1 + HORIZON].to_numpy()
        ex.append(np.prod(1 + s) - 1 - f.sum())
        v.append((s ** 2).sum())
    return float(np.mean(ex) / np.mean(v))


def build_strategies(ds: Dataset, returns: ReturnResult, close: pd.DataFrame, rf: pd.Series,
                     include_mv: bool = True) -> list[tuple[object, str]]:
    """(strategy, forecaster name) pairs."""
    best = returns.best
    runs = [(AllCash(), ZERO), (BuyAndHold(), ZERO),
            (SpyCash(spy_ratio(close, rf, sorted(ds.full["date"].unique()))), ZERO)]
    runs += [(TopKDropout(name), name) for name in returns.preds if name != ZERO]
    runs += [(RuleBasedRanker(best), best)]
    if include_mv:
        runs += [(MeanVariance("Markowitz, historical means", mu="historical", sigma="historical"), ZERO),
                 (MeanVariance("Markowitz, equal expected returns", sigma="historical"), ZERO),
                 (MeanVariance(MAIN), ZERO),
                 (MeanVariance(f"Markowitz + HAR risk + {best} returns"), best)]
    return runs


def eval_rows(ds: Dataset, returns: ReturnResult, risk: RiskResult, name: str) -> pd.DataFrame:
    """Eval rows with score, sigma_hat and r_hat."""
    r = ds.ev.copy()
    r["score"] = cs_zscore(r["date"], returns.preds[name][ds.eval_split])
    r["sigma_hat"] = risk.sigma_eval
    r["r_hat"] = expected_returns(r["score"], r["sigma_hat"], returns.dev_ic[name], ds.mu_market)
    return r


# 5) goal-conditioned ranker --------------------------------------------------------------------------
CERTIFIED = "Certified ranker (ours)"
RANKER = "Goal-conditioned ranker, consistency by penalty"
ABLATIONS = {
    "Ranker, trained on base holdings (milestone ranker)": {"own_holdings": False},
    "Ranker, no consistency loss": {"consistency_weight": 0.0},
    "Ranker, no trade band or cap": {"use_gate": False, "max_turnover": None},
}
WF_YEARS = (2014, 2015, 2016, 2017, 2018)       # walk-forward: train before each year, score that year
WF_EPOCHS = 12                                  # epochs scored per fold (0 = the untrained structure)
CANDIDATES = {"learned": {}, "learned + risk-miss rule": {"miss_rule": 0.5}}


@dataclass
class RankerResult:
    strategies: list
    history: pd.DataFrame
    models: dict
    config: dict
    selection: pd.DataFrame | None = None  # walk-forward scores of the certified ranker's candidates


def cross_fitted_sigma(rows: pd.DataFrame, risk_cols: list[str], n_folds: int = 4) -> np.ndarray:
    """Out-of-sample risk forecasts for training weeks: each block of years from a model fit on the others."""
    years = rows["date"].dt.year
    out = np.full(len(rows), np.nan)
    for block in np.array_split(np.array(sorted(years.unique())), n_folds):
        held = years.isin(block).to_numpy()
        out[held] = RiskForecast(risk_cols).fit(rows[~held]).predict(rows[held])
    return out


def training_weeks(ds: Dataset, close: pd.DataFrame, rf: pd.Series):
    """(tickers, training WeekData for 2005-2017, dev WeekData), cached on ds. Training weeks use
    cross-fitted risk forecasts; the risk-miss signal runs across training and dev in order."""
    if getattr(ds, "_weeks", None) is None:
        from .ranker import BaseQP, build_weeks
        from .ranker.data import attach_risk_miss
        tickers = sorted(ds.rows["ticker"].unique())
        fit_rows = (pd.concat([ds.parts[HISTORY], ds.train, ds.parts["train_dev"]])
                    .sort_values(["date", "ticker"]).reset_index(drop=True))
        log.info("[policies] cross-fitted risk forecasts and base portfolios for %d training weeks",
                 fit_rows["date"].nunique())
        qp = BaseQP(len(tickers))
        train_w = build_weeks(fit_rows, cross_fitted_sigma(fit_rows, ds.risk_cols), close, rf, tickers,
                              ds.mu_market, qp)
        dev_w = build_weeks(ds.dev, RiskForecast(ds.risk_cols).fit(fit_rows).predict(ds.dev), close, rf, tickers,
                            ds.mu_market, qp, h0=train_w.ca_end)
        attach_risk_miss(train_w, dev_w)
        ds._weeks = (tickers, train_w, dev_w)
    return ds._weeks


def walk_forward_select(all_w, cfg, seeds: int, years=WF_YEARS, epochs: int = WF_EPOCHS):
    """For each candidate and year: train on the weeks before the year (fixed length), score every epoch on
    that year simulated from cash. Returns (best candidate, best epoch count, per-fold scores)."""
    from dataclasses import replace

    from .ranker import train_certified
    from .ranker.data import slice_weeks

    rows = []
    for name, overrides in CANDIDATES.items():
        c = replace(cfg, **overrides, max_epochs=epochs, keep_last=True)
        for year in years:
            fit = slice_weeks(all_w, end=f"{year - 1}-12-31")
            held = slice_weeks(all_w, f"{year}-01-01", f"{year}-12-31")
            for seed in range(seeds):
                _, hist = train_certified(fit, held, c, seed)
                rows += [{"candidate": name, "year": year, "seed": seed, "epoch": h["epoch"], "loss": h["loss"]}
                         for h in hist]
            log.info("[walk-forward] %s, %d: loss by epoch %s", name, year,
                     " ".join(f"{v:.3f}" for v in pd.DataFrame(rows[-len(hist) * seeds:])
                              .groupby("epoch").loss.mean()))
    table = pd.DataFrame(rows)
    score = table.groupby(["candidate", "epoch"]).loss.mean()
    best, epoch = score.idxmin()
    log.info("[walk-forward] mean loss over %d years, by candidate and epoch:\n%s", len(years),
             score.unstack("epoch").round(4).to_string())
    return best, int(epoch), table


def fit_ranker(ds: Dataset, close: pd.DataFrame, rf: pd.Series, goals: list[Goal], seeds: int = 3,
               max_epochs: int = 40, ablations: bool = False) -> RankerResult:
    """Certified ranker (ours), the penalty-based ranker and their ablations."""
    from dataclasses import asdict, replace

    from .ranker import (
        BaseQP,
        CertifiedConfig,
        CertifiedRankerStrategy,
        RankerConfig,
        RankerStrategy,
        train_certified,
        train_ranker,
    )
    from .ranker.data import concat_weeks

    tickers, train_w, dev_w = training_weeks(ds, close, rf)
    history_pv_rv = (dev_w.pv, dev_w.rv)
    eval_qp, cov_cache = BaseQP(len(tickers)), {}
    strategies, history, models, configs = [], [], {}, {}

    # certified ranker: candidate and number of epochs chosen by walk-forward over 2014-2018, then trained once
    # on 2005-2018 for that many epochs (validation is never used to choose)
    all_w = concat_weeks(train_w, dev_w)
    cfg = CertifiedConfig(max_epochs=max_epochs)
    best, epochs, selection = walk_forward_select(all_w, cfg, seeds, epochs=min(WF_EPOCHS, max_epochs))
    final = replace(cfg, **CANDIDATES[best], max_epochs=epochs, keep_last=True)
    log.info("[ranker] walk-forward choice: %s, %d epochs; training %s on 2005-2018", best, epochs, CERTIFIED)

    def add(name, c, weeks=None, nets=None):
        if nets is None:
            nets = []
            for seed in range(seeds):
                net, hist = train_certified(weeks, dev_w, c, seed)
                nets.append(net)
                history.extend({"variant": name, "seed": seed, **h} for h in hist)
        models[name], configs[name] = nets, asdict(c)
        strategies.append((CertifiedRankerStrategy(name, nets, tickers, ds.mu_market, c, eval_qp, cov_cache,
                                                   goals, history_pv_rv, ca_start=dev_w.ca_end), ZERO))
        return nets

    nets = add(CERTIFIED, final, all_w)
    if ablations:
        add("Certified ranker, no loss-limit controller", replace(final, use_controller=False), nets=nets)
        add("Certified ranker, no trade bands", replace(final, use_band=False), all_w)
        add("Certified ranker, cost-free stock mix (previous)", replace(final, cost_aware_mix=False), all_w)
        add("Certified ranker, early-stopped on 2018 (previous protocol)", cfg, train_w)
        add("Certified ranker, untrained", replace(cfg, max_epochs=0), train_w)
        add("Certified ranker, untrained + risk-miss rule", replace(cfg, max_epochs=0, miss_rule=0.5), train_w)

    variants = {RANKER: {}, **(ABLATIONS if ablations else {})}
    for name, overrides in variants.items():
        cfg = RankerConfig(max_epochs=max_epochs, **overrides)
        log.info("[ranker] training: %s", name)
        nets = []
        for seed in range(seeds):
            net, hist = train_ranker(train_w, dev_w, cfg, seed)
            nets.append(net)
            history += [{"variant": name, "seed": seed, **h} for h in hist]
        models[name], configs[name] = nets, asdict(cfg)
        strategies.append((RankerStrategy(name, nets, tickers, ds.mu_market, cfg, eval_qp, cov_cache), ZERO))
    return RankerResult(strategies, pd.DataFrame(history), models, configs, selection)


def fit_published_baselines(ds: Dataset, close: pd.DataFrame, rf: pd.Series, goals: list[Goal],
                            seeds: int = 3) -> list:
    """DeepPPP and DLPO (published.py), trained on the same weeks as the ranker."""
    from .published import fit_published
    _, train_w, dev_w = training_weeks(ds, close, rf)
    return [(s, ZERO) for s in fit_published(train_w, dev_w, close, goals, seeds)]


# 6) backtests ------------------------------------------------------------------------------------
def run_backtests(runs, ds: Dataset, returns: ReturnResult, risk: RiskResult, close: pd.DataFrame,
                  rf: pd.Series, goals: list[Goal]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per_goal metrics, weekly records) for every strategy."""
    per_goal, weekly_all = [], []
    covs = covariances(eval_rows(ds, returns, risk, ZERO), close)
    for strat, fc_name in runs:
        log.info("[backtest] %s", strat.name)
        weekly = simulate(strat, eval_rows(ds, returns, risk, fc_name), close, rf, goals, covs)
        m = metrics(weekly, goals)
        m.insert(0, "strategy", strat.name)
        m.insert(1, "forecaster", fc_name)
        m.insert(2, "goal_aware", strat.goal_aware)
        per_goal.append(m)
        weekly_all.append(weekly.assign(strategy=strat.name))
    return pd.concat(per_goal, ignore_index=True), pd.concat(weekly_all, ignore_index=True)


# 7) comparison -----------------------------------------------------------------------------------
@dataclass
class Comparison:
    ce: pd.DataFrame          # CE (%/yr), strategy x goal
    deltas: pd.DataFrame      # vs. the main baseline, 95% intervals
    summary: pd.DataFrame
    reference: str | None
    vs_ours: pd.DataFrame | None = None   # certified ranker minus every other strategy, 95% intervals
    weekly: pd.DataFrame | None = None    # weekly records of every strategy and goal


def compare(per_goal: pd.DataFrame, weekly: pd.DataFrame, returns: ReturnResult, goals: list[Goal],
            eval_split: str) -> Comparison:
    order = list(dict.fromkeys(per_goal["strategy"]))
    goal_names = [g.name for g in goals]
    ce = (100 * per_goal.pivot(index="strategy", columns="goal", values="CE_return")).reindex(index=order,
                                                                                              columns=goal_names)
    ref = MAIN if MAIN in order else None

    def paired(a, b):
        """CE of strategy a minus strategy b per goal, paired 4-week block bootstrap."""
        rows = []
        for g in goal_names:
            ua = weekly[(weekly["strategy"] == a) & (weekly["goal"] == g)].sort_values("date")["U"]
            ub = weekly[(weekly["strategy"] == b) & (weekly["goal"] == g)].sort_values("date")["U"]
            d, lo, hi = block_bootstrap_diff(ua.to_numpy(), ub.to_numpy())
            rows.append({"goal": g, "dCE_pct": 100 * d, "lo95_pct": 100 * lo, "hi95_pct": 100 * hi,
                         "significant": lo > 0 or hi < 0})
        return rows

    deltas = [{"strategy": s, **r} for s in order for r in paired(s, ref)] if ref else []
    vs_ours = ([{"other": s, **r} for s in order if s != CERTIFIED for r in paired(CERTIFIED, s)]
               if CERTIFIED in order else [])
    summary = (per_goal.groupby(["strategy", "forecaster", "goal_aware"], sort=False)
               [["CE_return", "ann_return", "ann_vol", "sharpe", "max_drawdown", "turnover", "invested",
                 "violation_rate"]].mean().reset_index())
    by_fc = returns.table.set_index("forecaster")
    summary.insert(3, "forecast_rank_IC", summary["forecaster"].map(by_fc[f"{eval_split}_rank_IC"]))
    summary.loc[summary["forecaster"] == ZERO, "forecast_rank_IC"] = np.nan
    return Comparison(ce, pd.DataFrame(deltas), summary, ref, pd.DataFrame(vs_ours) if vs_ours else None,
                      weekly.drop(columns=["held"], errors="ignore"))
