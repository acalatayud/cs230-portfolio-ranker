"""Fit the stage-2 deep risk and return forecasters (and the HAR reference) year by year and write their forecasts.

  python build_forecasts.py --model_dir experiments/forecasters/deep_price_news_earn --device mps

Reads <model_dir>/params.json ("pipeline": "panel_forecast", panel/params.py). Writes the forecast files under the
data root (default forecasts/<tag>.npz and forecasts/har.npz), which panel experiments name in their params.json,
and in <model_dir>: forecast_training.csv (epochs and dev loss per year, target and seed), forecast_scores.csv
(QLIKE and rank ICs per year, up to score_until), checkpoints/<year>/, train.log and run.json.
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import time
from pathlib import Path

import torch

from ..panel import config as panel_config
from ..panel.config import data_root, resolve
from ..panel.forecast import build
from ..panel.params import PanelForecastParams
from ..params import load_params
from ..utils import file_fingerprint, set_logger, set_seed, write_manifest

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="build_forecasts", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", "--model-dir", type=Path, required=True,
                    help="forecaster experiment directory with params.json")
    ap.add_argument("--data_root", "--data-root", type=Path, default=None,
                    help="where relative paths in params.json point (default: $PR_DATA_ROOT or "
                         "<main repo>/data/processed)")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    params = load_params(args.model_dir / "params.json")
    if not isinstance(params, PanelForecastParams):
        raise SystemExit(f"{args.model_dir}/params.json is not a forecaster experiment (\"pipeline\": "
                         "\"panel_forecast\"); train it with train.py")
    set_logger(args.model_dir / "train.log", args.verbose)
    set_seed(params.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = args.device if args.device != "auto" else (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    started = time.time()
    root = data_root(args.data_root)
    scores = build(params, args.model_dir, root, device)
    earnings = resolve(params.earnings, root)
    industry = resolve(params.industry, root) or (earnings / "industry.csv" if earnings else None)
    inputs = [resolve(params.panel, root), resolve(params.news, root), earnings, industry]
    write_manifest(args.model_dir, {"model_dir": str(args.model_dir), "params": dataclasses.asdict(params),
                                    "device": device, "data_root": str(root)},
                   file_fingerprint(*([] if params.synthetic else inputs)), started,
                   {"outputs": [str(resolve(params.har_output, root))]
                    + ([] if params.har_only else [str(resolve(params.output_path(), root))])},
                   config_module=panel_config)
    log.info("\nDone in %.0f min", (time.time() - started) / 60)
    return scores


if __name__ == "__main__":
    main()
