"""Train every model of an experiment on pre-evaluation data and save it in the experiment directory.

  python train.py --model_dir experiments/base_model                 # stage 1 (37 stocks)
  python train.py --model_dir experiments/v2_500 --split val         # stage 2 (panel): models for each val year

Reads <model_dir>/params.json; its "pipeline" key picks the experiment kind (params.py).
Stage 1 (an empty {} uses the defaults): writes train.log, fitted.joblib, checkpoints/, ranker_training.csv,
ranker_selection.csv, metrics_dev.json and train_run.json. Validation and test weeks are never loaded here.
Stage 2 is rolling-origin, so each split has its own models, each trained on the years before the one it decides:
see cli/panel.py.
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import time
from pathlib import Path

import numpy as np

from ..checkpoints import PolicyContext, TrainedExperiment, save_trained
from ..data.dataset import Market, load_market, prepare_data
from ..panel.params import PanelExperimentParams, PanelForecastParams
from ..params import ExperimentParams
from ..params import load_params as read_params
from ..strategies.baselines import SpyCash
from ..strategies.registry import experiment_goals
from ..training.forecasters import fit_return_models, fit_risk_model, return_models
from ..training.published import fit_published
from ..training.ranker import TrainedRankers, fit_rankers
from ..training.weeks import build_policy_weeks
from ..utils import fingerprint, save_dict_to_json, set_logger, set_seed, write_manifest
from .panel import add_runtime_args, runtime_from, train_panel

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="train", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", "--model-dir", type=Path, required=True,
                    help="experiment directory with params.json")
    ap.add_argument("--split", default="val", choices=["val", "test"],
                    help="panel experiments: the years to train models for (test: once, at the end)")
    ap.add_argument("--force", action="store_true", help="panel: allow training for the test split again")
    ap.add_argument("-v", "--verbose", action="store_true")
    add_runtime_args(ap)
    return ap.parse_args(argv)


def load_params(model_dir: Path) -> ExperimentParams | PanelExperimentParams | PanelForecastParams:
    path = model_dir / "params.json"
    if not path.exists():
        raise FileNotFoundError(f"no params.json in {model_dir} (copy experiments/base_model/params.json, or "
                                "experiments/v2_500/params.json for the panel)")
    return read_params(path)


def dev_metrics(trained: TrainedExperiment) -> dict:
    """Scalars chosen on, or reported for, the dev year (metrics_dev.json)."""
    out: dict = {f"dev_rank_IC/{n}": v for n, v in trained.returns.dev_ic.items()}
    out["best_forecaster"] = trained.returns.best
    out.update({f"risk_dev_{k}": v for k, v in trained.risk.dev.items()})
    rankers = trained.rankers
    if rankers is not None and rankers.history is not None and len(rankers.history):
        last = rankers.history.groupby(["variant", "seed"], sort=False).tail(1)
        in_sample = last.groupby("variant", sort=False)["dev_in_sample"].any() if "dev_in_sample" in last else {}
        for v, x in last.groupby("variant", sort=False)["loss"].mean().items():
            # models fit on 2005-2018 are scored on 2018, which they were trained on: reported as a fit loss
            key = "fit_loss_2018_in_sample" if bool(in_sample.get(v, False)) else "dev_loss"
            out[f"{key}/{v}"] = float(x)
        out.update({f"walk_forward/{k}": v for k, v in rankers.choice.items()})
    return out


def train(model_dir: Path, params: ExperimentParams, market: Market) -> TrainedExperiment:
    ds = prepare_data(market)
    risk = fit_risk_model(ds)
    returns = fit_return_models(ds, return_models(ds, params.data.use_news, params.forecast.use_lstm))
    spy_ratio = SpyCash.fit_ratio(market.close, market.rf, sorted(ds.full["date"].unique()))
    goals = experiment_goals(params)

    rankers: TrainedRankers | None = None
    published = policy = None
    if params.ranker.enabled or params.published:
        weeks = build_policy_weeks(ds, market)
        policy = PolicyContext(weeks.tickers, np.asarray(weeks.dev.pv), np.asarray(weeks.dev.rv),
                               np.asarray(weeks.dev.ca_end))
        if params.ranker.enabled:
            rankers = fit_rankers(weeks, params.ranker)
        if params.published:
            published = fit_published(weeks.train, weeks.dev, market.close, goals, seeds=params.ranker.seeds)
    trained = TrainedExperiment(risk, returns, spy_ratio, rankers, published, policy)

    save_trained(model_dir, trained)
    if rankers is not None:
        rankers.history.to_csv(model_dir / "ranker_training.csv", index=False)
        if rankers.selection is not None:
            rankers.selection.to_csv(model_dir / "ranker_selection.csv", index=False)
    save_dict_to_json(dev_metrics(trained), model_dir / "metrics_dev.json")
    return trained


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    params = load_params(args.model_dir)
    if isinstance(params, PanelForecastParams):
        raise SystemExit(f"{args.model_dir} describes forecasters: run build_forecasts.py --model_dir {args.model_dir}")
    if isinstance(params, PanelExperimentParams):
        return train_panel(args.model_dir, params, args.split, runtime_from(args), args.force, args.verbose)
    if args.split != "val":
        raise SystemExit("stage-1 experiments train once on pre-validation data; --split is for panel experiments")
    set_logger(args.model_dir / "train.log", args.verbose)
    set_seed(params.seed)
    started = time.time()
    market = load_market(params.data)
    trained = train(args.model_dir, params, market)
    write_manifest(args.model_dir, {"model_dir": str(args.model_dir), "params": dataclasses.asdict(params)},
                   fingerprint(market.close, market.volume, market.fred), started, name="train_run.json")
    log.info("\nTrained models saved to %s/  (%.0fs)", args.model_dir, time.time() - started)
    return trained


if __name__ == "__main__":
    main()
