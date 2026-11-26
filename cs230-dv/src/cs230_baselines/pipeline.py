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
                 parts={s: rows[rows["split"] == s].reset_index(drop=True) for s in FIT_SPLITS + [eval_split]},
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
    risk = RiskForecast(ds.risk_cols).fit(ds.train)
    diag = [{"model": risk.name, "split": s, **risk_metrics(ds.parts[s], risk.predict(ds.parts[s]))}
            for s in FIT_SPLITS]
    risk_dev = risk_metrics(ds.dev, risk.predict(ds.dev))
    sigma_ev = risk.fit(ds.full).predict(ds.ev)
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
CERTIFIED_ABLATIONS = {
    "Certified ranker, no loss-limit controller": {"use_controller": False},
    "Certified ranker, no trade bands": {"use_band": False},
    "Certified ranker, untrained (base mix, Merton exposure)": {"max_epochs": 0},
}


@dataclass
class RankerResult:
    strategies: list
    history: pd.DataFrame
    models: dict
    config: dict


def cross_fitted_sigma(rows: pd.DataFrame, risk_cols: list[str], n_folds: int = 4) -> np.ndarray:
    """Out-of-sample risk forecasts for training weeks: each block of years from a model fit on the others."""
    years = rows["date"].dt.year
    out = np.full(len(rows), np.nan)
    for block in np.array_split(np.array(sorted(years.unique())), n_folds):
        held = years.isin(block).to_numpy()
        out[held] = RiskForecast(risk_cols).fit(rows[~held]).predict(rows[held])
    return out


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
        build_weeks,
        train_certified,
        train_ranker,
    )

    tickers = sorted(ds.rows["ticker"].unique())
    fit_rows = pd.concat([ds.train, ds.parts["train_dev"]]).sort_values(["date", "ticker"]).reset_index(drop=True)
    log.info("[ranker] cross-fitted risk forecasts and base portfolios for %d training weeks",
             fit_rows["date"].nunique())
    qp = BaseQP(len(tickers))
    train_w = build_weeks(fit_rows, cross_fitted_sigma(fit_rows, ds.risk_cols), close, rf, tickers,
                          ds.mu_market, qp)
    dev_sigma = RiskForecast(ds.risk_cols).fit(fit_rows).predict(ds.dev)
    dev_w = build_weeks(ds.dev, dev_sigma, close, rf, tickers, ds.mu_market, qp)

    eval_qp, cov_cache = BaseQP(len(tickers)), {}
    strategies, history, models, configs = [], [], {}, {}

    cfg = CertifiedConfig(max_epochs=max_epochs)
    log.info("[ranker] training: %s", CERTIFIED)
    nets = []
    for seed in range(seeds):
        net, hist = train_certified(train_w, dev_w, cfg, seed)
        nets.append(net)
        history += [{"variant": CERTIFIED, "seed": seed, **h} for h in hist]
    models[CERTIFIED], configs[CERTIFIED] = nets, asdict(cfg)
    strategies.append((CertifiedRankerStrategy(CERTIFIED, nets, tickers, ds.mu_market, cfg, eval_qp, cov_cache,
                                               goals), ZERO))
    for name, overrides in (CERTIFIED_ABLATIONS if ablations else {}).items():
        acfg = replace(cfg, **overrides)
        abl_nets = nets
        if {"use_band", "max_epochs"} & set(overrides):
            log.info("[ranker] training: %s", name)
            abl_nets = []
            for seed in range(seeds):
                net, hist = train_certified(train_w, dev_w, acfg, seed)
                abl_nets.append(net)
                history += [{"variant": name, "seed": seed, **h} for h in hist]
            models[name] = abl_nets
        configs[name] = asdict(acfg)
        strategies.append((CertifiedRankerStrategy(name, abl_nets, tickers, ds.mu_market, acfg, eval_qp, cov_cache,
                                                   goals), ZERO))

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
    return RankerResult(strategies, pd.DataFrame(history), models, configs)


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


def compare(per_goal: pd.DataFrame, weekly: pd.DataFrame, returns: ReturnResult, goals: list[Goal],
            eval_split: str) -> Comparison:
    order = list(dict.fromkeys(per_goal["strategy"]))
    goal_names = [g.name for g in goals]
    ce = (100 * per_goal.pivot(index="strategy", columns="goal", values="CE_return")).reindex(index=order,
                                                                                              columns=goal_names)
    ref = MAIN if MAIN in order else None
    deltas = []
    if ref:
        for s in order:
            for g in goal_names:
                u = weekly[(weekly["strategy"] == s) & (weekly["goal"] == g)].sort_values("date")["U"]
                u0 = weekly[(weekly["strategy"] == ref) & (weekly["goal"] == g)].sort_values("date")["U"]
                d, lo, hi = block_bootstrap_diff(u.to_numpy(), u0.to_numpy())
                deltas.append({"strategy": s, "goal": g, "dCE_pct": 100 * d, "lo95_pct": 100 * lo,
                               "hi95_pct": 100 * hi, "significant": lo > 0 or hi < 0})
    summary = (per_goal.groupby(["strategy", "forecaster", "goal_aware"], sort=False)
               [["CE_return", "ann_return", "ann_vol", "sharpe", "max_drawdown", "turnover", "invested",
                 "violation_rate"]].mean().reset_index())
    by_fc = returns.table.set_index("forecaster")
    summary.insert(3, "forecast_rank_IC", summary["forecaster"].map(by_fc[f"{eval_split}_rank_IC"]))
    summary.loc[summary["forecaster"] == ZERO, "forecast_rank_IC"] = np.nan
    return Comparison(ce, pd.DataFrame(deltas), summary, ref)
