"""Stage-2 (panel) experiments behind train.py and evaluate.py: logging, the test-once rule, metrics and manifests.

  python train.py    --model_dir experiments/v2_500 [--split val|test] [--device cpu] [--workers 6]
  python evaluate.py --model_dir experiments/v2_500 [--split val|test] [--workers 6]

train.py writes checkpoints/<year>/, <split>/ranker_selection.csv, <split>/ranker_choices.csv,
<split>/train_run.json and train_<split>.log; evaluate.py writes the tables in <split>/ (panel/reporting.py),
<split>/run.json, metrics_<split>.json and evaluate_<split>.log.
"""
from __future__ import annotations

import dataclasses
import logging
import time
from pathlib import Path

from ..panel import config as panel_config
from ..panel import experiment
from ..panel.experiment import Runtime, Setup
from ..panel.params import PanelExperimentParams
from ..utils import file_fingerprint, save_dict_to_json, set_logger, set_seed, write_manifest

log = logging.getLogger(__name__)


def check_test_once(model_dir: Path, split: str, force: bool) -> None:
    """The test years are evaluated once: refuse when metrics_test.json exists, unless forced."""
    if split == "test" and (Path(model_dir) / "metrics_test.json").exists() and not force:
        raise SystemExit(f"{model_dir} was already evaluated on the test split; the test set is used once "
                         "(pass --force to override)")


def _manifest_args(model_dir: Path, params: PanelExperimentParams, split: str, runtime: Runtime) -> dict:
    return {"model_dir": str(model_dir), "split": split, "params": dataclasses.asdict(params),
            "runtime": dataclasses.asdict(runtime)}


def train_panel(model_dir: Path, params: PanelExperimentParams, split: str, runtime: Runtime, force: bool = False,
                verbose: bool = False, setup: Setup | None = None) -> Setup:
    check_test_once(model_dir, split, force)
    set_logger(Path(model_dir) / f"train_{split}.log", verbose)
    set_seed(params.seed)
    started = time.time()
    s = setup or experiment.prepare(params, split, runtime)
    experiment.train(s, params, model_dir)
    write_manifest(Path(model_dir) / split, _manifest_args(model_dir, params, split, runtime),
                   file_fingerprint(*s.inputs), started, experiment.manifest_extra(s), name="train_run.json",
                   config_module=panel_config)
    log.info("\nTrained models saved to %s/checkpoints/  (%.0f min)", model_dir, (time.time() - started) / 60)
    return s


def evaluate_panel(model_dir: Path, params: PanelExperimentParams, split: str, runtime: Runtime,
                   force: bool = False, verbose: bool = False, setup: Setup | None = None) -> dict:
    check_test_once(model_dir, split, force)
    set_logger(Path(model_dir) / f"evaluate_{split}.log", verbose)
    set_seed(params.seed)
    started = time.time()
    s = setup or experiment.prepare(params, split, runtime)
    _, metrics = experiment.evaluate(s, params, model_dir, runtime.workers, runtime.device)
    save_dict_to_json(metrics, Path(model_dir) / f"metrics_{split}.json")
    write_manifest(Path(model_dir) / split, _manifest_args(model_dir, params, split, runtime),
                   file_fingerprint(*s.inputs), started, experiment.manifest_extra(s), config_module=panel_config)
    if params.data.synthetic:
        log.info("NOTE: synthetic panel. These numbers only show the code runs; never report them.")
    log.info("\nSaved to %s/  (%.0f min)", Path(model_dir) / split, (time.time() - started) / 60)
    return metrics


def add_runtime_args(ap) -> None:
    """Flags of panel experiments that do not change the results (stage 1 ignores them)."""
    g = ap.add_argument_group("panel experiments (stage 2)")
    g.add_argument("--data_root", "--data-root", type=Path, default=None,
                   help="where relative data paths in params.json point (default: $PR_DATA_ROOT or "
                        "<main repo>/data/processed)")
    g.add_argument("--device", default="cpu", help="torch device for the ranker and DeepPPP (cpu, cuda, mps)")
    g.add_argument("--threads", type=int, default=8, help="torch CPU threads")
    g.add_argument("--workers", type=int, default=1, help="processes for the Markowitz backtests")


def runtime_from(args) -> Runtime:
    return Runtime(data_root=args.data_root, device=args.device, threads=args.threads, workers=args.workers)
