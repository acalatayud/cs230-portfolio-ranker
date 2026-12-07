"""Fit the risk model and the return models on pre-evaluation data only.

Each model is fit on train and scored on train / train-dev / dev (diagnostics, model choice); models with
refit_on_full are then refit on all pre-evaluation weeks. The fitted models and their dev scores are saved;
evaluation.forecasts scores them on the evaluation split.
"""
from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import SPLITS
from ..data.dataset import FIT_SPLITS, HISTORY, Dataset
from ..data.features import SEQ_FEATURES, make_sequences, sequence_stats
from ..evaluation.metrics import forecast_metrics, risk_metrics
from ..model.forecasters import (
    ZERO,
    Forecaster,
    ForecastInput,
    GBTForecast,
    LSTMForecast,
    RidgeForecast,
    ZeroForecast,
    ensemble,
)
from ..model.risk import RiskForecast

log = logging.getLogger(__name__)

ENSEMBLE = "Ensemble"


@dataclass
class FittedRisk:
    model: RiskForecast                 # fit on the extra history and all pre-evaluation weeks
    diagnostics: list[dict]             # the train-fit model on train / train-dev / dev
    dev: dict                           # the train-fit model's dev metrics


@dataclass
class FittedReturns:
    models: dict[str, Forecaster]       # final models, in table order
    ensemble_members: list[str]         # [] when there is no ensemble
    dev_metrics: dict[str, dict]        # forecaster (incl. the ensemble) -> forecast_metrics on dev
    diagnostics: dict[str, list[dict]]  # forecaster -> rows for train / train-dev / dev
    best: str                           # highest dev rank IC

    @property
    def dev_ic(self) -> dict[str, float]:
        return {n: m["rank_IC"] for n, m in self.dev_metrics.items()}

    @property
    def names(self) -> list[str]:
        return list(self.dev_metrics)


def fit_risk_model(ds: Dataset) -> FittedRisk:
    log.info("[risk] HAR risk model")
    risk = RiskForecast(ds.risk_cols).fit(pd.concat([ds.parts[HISTORY], ds.train], ignore_index=True))
    diag = [{"model": risk.name, "split": s, **risk_metrics(ds.parts[s], risk.predict(ds.parts[s]))}
            for s in FIT_SPLITS]
    dev = risk_metrics(ds.dev, risk.predict(ds.dev))
    final = RiskForecast(ds.risk_cols).fit(pd.concat([ds.parts[HISTORY], ds.full], ignore_index=True))
    log.info("[risk] dev: %s", {k: round(v, 4) for k, v in dev.items()})
    return FittedRisk(final, diag, dev)


def return_models(ds: Dataset, use_news: bool = False, use_lstm: bool = True) -> list[Forecaster]:
    """The return forecasters compared in the experiment (the zero forecast first)."""
    models: list[Forecaster] = [ZeroForecast(), RidgeForecast(ds.price_cols, "Ridge (price)"),
                                GBTForecast(ds.price_cols, "GBT (price)")]
    if use_news:
        models += [RidgeForecast(ds.news_cols, "Ridge (price + news)"), GBTForecast(ds.news_cols, "GBT (price + news)")]
    if use_lstm and importlib.util.find_spec("torch"):
        models.append(LSTMForecast(n_features=len(SEQ_FEATURES)))
    elif use_lstm:
        log.warning("[lstm] torch not installed; skipping the LSTM baseline")
    return models


def forecast_inputs(ds: Dataset, splits: list[str], with_sequences: bool) -> dict[str, ForecastInput]:
    seqs: dict[str, np.ndarray] = {}
    if with_sequences:
        log.info("[lstm] building 60-day windows ...")
        stats = sequence_stats(ds.daily, SPLITS["train"][1])
        seqs = {s: make_sequences(ds.parts[s], ds.daily, stats) for s in splits}
    return {s: ForecastInput(ds.parts[s], seqs.get(s)) for s in splits}


def fit_return_models(ds: Dataset, models: list[Forecaster]) -> FittedReturns:
    inputs = forecast_inputs(ds, FIT_SPLITS, any(m.needs_sequences for m in models))
    full = ForecastInput(ds.full)
    preds: dict[str, dict[str, np.ndarray]] = {}
    for m in models:
        log.info("[forecast] %s", m.name)
        m.fit(inputs["train"], dev=inputs["dev"])
        preds[m.name] = {s: m.predict(inputs[s]) for s in FIT_SPLITS}
        if m.refit_on_full:
            m.fit(full, dev=inputs["dev"])
    dev_ic = {n: forecast_metrics(ds.dev, p["dev"])["rank_IC"] for n, p in preds.items()}

    # ensemble of models with positive dev IC (all if none)
    skilled = [n for n in preds if n != ZERO]
    members = [n for n in skilled if dev_ic[n] > 0] or skilled
    if len(members) > 1:
        preds[ENSEMBLE] = {s: ensemble(ds.parts[s]["date"], [preds[n][s] for n in members]) for s in FIT_SPLITS}
        log.info("[forecast] %s of: %s", ENSEMBLE, ", ".join(members))
    else:
        members = []

    dev_metrics = {n: forecast_metrics(ds.dev, p["dev"]) for n, p in preds.items()}
    diagnostics = {n: [{"model": n, "split": s, **forecast_metrics(ds.parts[s], p[s])} for s in FIT_SPLITS]
                   for n, p in preds.items() if n != ZERO}
    best = pd.Series({n: v["rank_IC"] for n, v in dev_metrics.items() if n != ZERO}).idxmax()
    log.info("%s", pd.DataFrame([{"forecaster": n, **{f"dev_{k}": v for k, v in d.items()}}
                                 for n, d in dev_metrics.items()]).round(4).to_string(index=False))
    log.info("[forecast] best on dev: %s (IC %.4f)", best, dev_metrics[best]["rank_IC"])
    return FittedReturns({m.name: m for m in models}, members, dev_metrics, diagnostics, best)
