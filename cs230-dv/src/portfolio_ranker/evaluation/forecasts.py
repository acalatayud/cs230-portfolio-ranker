"""Score the trained forecasters on the evaluation split: the risk model's sigma for every evaluation row, the
return models' forecasts, and the forecaster tables (dev scores from training next to evaluation scores)."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.dataset import FIT_SPLITS, Dataset
from ..model.forecasters import ZERO, ensemble
from ..training.forecasters import ENSEMBLE, FittedReturns, FittedRisk, forecast_inputs
from .metrics import forecast_metrics, risk_metrics

log = logging.getLogger(__name__)


@dataclass
class RiskResult:
    sigma_eval: np.ndarray
    table: pd.DataFrame
    diagnostics: list[dict]


@dataclass
class ReturnResult:
    preds: dict[str, np.ndarray]        # forecaster -> forecast for every evaluation row
    dev_ic: dict[str, float]
    table: pd.DataFrame
    diagnostics: list[dict]
    best: str


def evaluate_risk_model(fitted: FittedRisk, ds: Dataset) -> RiskResult:
    split, name = ds.eval_split, fitted.model.name
    sigma_ev = fitted.model.predict(ds.ev)
    ev = risk_metrics(ds.ev, sigma_ev)
    table = pd.DataFrame([
        {"risk_model": name, **{f"dev_{k}": v for k, v in fitted.dev.items()},
         **{f"{split}_{k}": v for k, v in ev.items()}},
        {"risk_model": "Trailing 20-day vol (reference)",
         **{f"dev_{k}": v for k, v in risk_metrics(ds.dev, ds.dev["vol20"]).items()},
         **{f"{split}_{k}": v for k, v in risk_metrics(ds.ev, ds.ev["vol20"]).items()}},
    ])
    log.info("%s", table.round(4).to_string(index=False))
    return RiskResult(sigma_ev, table, fitted.diagnostics + [{"model": name, "split": split, **ev}])


def evaluate_return_models(fitted: FittedReturns, ds: Dataset) -> ReturnResult:
    split = ds.eval_split
    data = forecast_inputs(ds, [split], any(m.needs_sequences for m in fitted.models.values()))[split]
    preds = {n: m.predict(data) for n, m in fitted.models.items()}
    if fitted.ensemble_members:
        preds[ENSEMBLE] = ensemble(ds.ev["date"], [preds[n] for n in fitted.ensemble_members])
    ev = {n: forecast_metrics(ds.ev, preds[n]) for n in fitted.names}
    table = pd.DataFrame([{"forecaster": n, **{f"dev_{k}": v for k, v in fitted.dev_metrics[n].items()},
                           **{f"{split}_{k}": v for k, v in ev[n].items()}} for n in fitted.names])
    diagnostics = [row for n in fitted.names if n != ZERO
                   for row in fitted.diagnostics[n] + [{"model": n, "split": split, **ev[n]}]]
    log.info("%s", table.round(4).to_string(index=False))
    return ReturnResult({n: preds[n] for n in fitted.names}, fitted.dev_ic, table, diagnostics, fitted.best)


def diagnostics_table(risk: RiskResult, returns: ReturnResult, eval_split: str) -> pd.DataFrame:
    """Every model on train / train-dev / dev / evaluation (CS230 bias, variance and mismatch reading)."""
    diag = pd.DataFrame(risk.diagnostics + returns.diagnostics)
    ic = diag.assign(IC=diag["rank_IC"].fillna(diag["vol_rank_IC"]))
    log.info("\n[diagnostics] rank IC (return models) / vol rank IC (risk model) by split:\n%s",
             ic.pivot(index="model", columns="split", values="IC")[FIT_SPLITS + [eval_split]].round(4).to_string())
    return diag
