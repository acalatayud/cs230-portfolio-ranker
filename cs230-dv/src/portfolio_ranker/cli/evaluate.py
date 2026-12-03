"""Evaluate a trained experiment on the validation or test split: load its saved models, backtest every
strategy, write the result tables and metrics_<split>.json.

  python evaluate.py --model_dir experiments/base_model --split val
  python evaluate.py --model_dir experiments/base_model --split test     # once, at the end (CS230)
  python evaluate.py --model_dir experiments/v2_500 --split val --workers 6   # stage 2 (panel), see cli/panel.py

The test split refuses to run twice for the same experiment unless --force is given.
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import time
from pathlib import Path

from ..checkpoints import load_trained
from ..data.dataset import Market, load_market, prepare_data
from ..evaluation.backtest import run_backtests
from ..evaluation.forecasts import diagnostics_table, evaluate_return_models, evaluate_risk_model
from ..evaluation.reporting import headline_metrics, log_headline, save_tables
from ..evaluation.stats import Comparison, compare
from ..panel.params import PanelExperimentParams, PanelForecastParams
from ..params import ExperimentParams
from ..strategies.registry import build_strategies, experiment_goals
from ..utils import fingerprint, save_dict_to_json, set_logger, set_seed, write_manifest
from .panel import add_runtime_args, evaluate_panel, runtime_from
from .train import load_params

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="evaluate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", "--model-dir", type=Path, required=True, help="a trained experiment directory")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--force", action="store_true", help="allow evaluating on the test split again")
    ap.add_argument("-v", "--verbose", action="store_true")
    add_runtime_args(ap)
    return ap.parse_args(argv)


def evaluate(model_dir: Path, params: ExperimentParams, market: Market, split: str) -> Comparison:
    ds = prepare_data(market, split)
    trained = load_trained(model_dir)
    risk = evaluate_risk_model(trained.risk, ds)
    returns = evaluate_return_models(trained.returns, ds)
    diagnostics = diagnostics_table(risk, returns, split)
    goals = experiment_goals(params)
    runs = build_strategies(params, trained, ds.mu_market, list(returns.preds), goals)
    per_goal, weekly = run_backtests(runs, ds, returns, risk, market.close, market.rf, goals)
    comparison = compare(per_goal, weekly, returns, goals, split)

    out = model_dir / split
    out.mkdir(parents=True, exist_ok=True)
    save_tables(out, {"forecasters": returns.table, "risk_forecasters": risk.table, "diagnostics": diagnostics,
                      "per_goal": per_goal}, comparison)
    save_dict_to_json(headline_metrics(comparison), model_dir / f"metrics_{split}.json")
    return comparison


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    if args.split == "test" and (args.model_dir / "metrics_test.json").exists() and not args.force:
        raise SystemExit(f"{args.model_dir} was already evaluated on the test split; the test set is used once "
                         "(pass --force to override)")
    params = load_params(args.model_dir)
    if isinstance(params, PanelForecastParams):
        raise SystemExit(f"{args.model_dir} describes forecasters: build_forecasts.py scores them")
    if isinstance(params, PanelExperimentParams):
        return evaluate_panel(args.model_dir, params, args.split, runtime_from(args), args.force, args.verbose)
    set_logger(args.model_dir / f"evaluate_{args.split}.log", args.verbose)
    set_seed(params.seed)
    started = time.time()
    market = load_market(params.data)
    comparison = evaluate(args.model_dir, params, market, args.split)
    write_manifest(args.model_dir / args.split,
                   {"model_dir": str(args.model_dir), "split": args.split, "params": dataclasses.asdict(params)},
                   fingerprint(market.close, market.volume, market.fred), started)
    log_headline(comparison)
    if params.data.synthetic:
        log.info("\nNOTE: synthetic data. These numbers only show the code runs; never report them.")
    log.info("\nSaved to %s/  (%.0fs)", args.model_dir / args.split, time.time() - started)
    return comparison


if __name__ == "__main__":
    main()
