"""CS230 entry points for the 500 and 1000-stock experiments.

An experiment folder whose params.json has "pipeline": "panel" is one run of the policy on the stock panel:

  train.py --model_dir DIR                 trains the GRU forecasters described under "train" and saves them
                                           where "evaluate" reads them (skipped if that file already exists)
  evaluate.py --model_dir DIR --split S    runs the rolling evaluation described under "evaluate" on the folder's
                                           split ("val" = development years, "test" = 2021-2023) and writes the
                                           result tables into DIR

The policy itself is refit every January inside the evaluation, as the rolling protocol requires, so train.py
has only the forecasters to train. A folder that already holds results is never overwritten without --force.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)
SPLITS = ("val", "test")


def panel_params(model_dir: Path) -> dict | None:
    """The folder's params.json if it describes a panel experiment, else None (the 37-stock pipeline)."""
    path = Path(model_dir) / "params.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data if data.get("pipeline") == "panel" else None


def to_argv(options: dict) -> list[str]:
    """{"top_n": 500, "ablations": True, "news": None} -> ["--top-n", "500", "--ablations"]."""
    argv: list[str] = []
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if value is None or value is False:
            continue
        argv += [flag] if value is True else [flag, str(value)]
    return argv


def forecast_file(train: dict) -> Path:
    """Where panel/forecast.py saves the forecasts for these settings."""
    tag = train.get("tag") or "deep_" + "_".join(
        ["price"] + (["news"] if train.get("news") else []) + (["earn"] if train.get("earnings") else []))
    return Path(train.get("out", "data/processed/forecasts")) / f"{tag}.npz"


def train_panel(model_dir: Path, params: dict) -> Path:
    train = params.get("train", {})
    target = forecast_file(train)
    if target.exists():
        print(f"{target} already exists: the forecasters for {model_dir} are trained (delete the file to retrain)")
        return target
    from ..panel import forecast
    forecast.main(to_argv(train))
    return target


def evaluate_panel(model_dir: Path, params: dict, split: str, force: bool = False) -> None:
    expected = params.get("split", "val")
    if expected not in SPLITS:
        raise SystemExit(f"{model_dir}/params.json: split must be one of {SPLITS}, not {expected!r}")
    if split != expected:
        raise SystemExit(f"{model_dir} is a '{expected}' experiment: run it with --split {expected}")
    if (Path(model_dir) / "per_goal.csv").exists() and not force:
        raise SystemExit(f"{model_dir} already holds results; pass --force to run it again"
                         + (" (the test years are meant to be used once)" if split == "test" else ""))
    argv = [str(model_dir)] + to_argv(params.get("evaluate", {}))
    if split == "test":
        argv += ["--test"] + (["--force"] if force else [])
    from ..panel import run
    run.main(argv)
