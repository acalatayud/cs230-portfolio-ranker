"""Train and evaluate a panel experiment in one command, building the inputs once (train.py + evaluate.py).

  python -m portfolio_ranker.panel.run --model_dir experiments/v2_500 --workers 6
  python -m portfolio_ranker.panel.run --model_dir /tmp/syn --synthetic     # fake panel, no data: checks the code

With --synthetic and no params.json in --model_dir, a quick synthetic experiment (1 seed, 1 walk-forward fold and
epoch, no DeepPPP) is written there first. For reported experiments use train.py and evaluate.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..cli.panel import add_runtime_args, check_test_once, evaluate_panel, runtime_from, train_panel
from ..params import load_params
from ..utils import set_logger
from . import experiment
from .params import PanelDataParams, PanelExperimentParams, PanelPublishedParams, PanelRankerParams


def quick_synthetic_params() -> PanelExperimentParams:
    return PanelExperimentParams(data=PanelDataParams(synthetic=True),
                                 ranker=PanelRankerParams(seeds=1, wf_folds=1, wf_epochs=1),
                                 published=PanelPublishedParams(enabled=False))


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(prog="panel.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", "--model-dir", type=Path, required=True)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--force", action="store_true", help="allow the test split again")
    ap.add_argument("--synthetic", action="store_true", help="write a quick synthetic params.json if none exists")
    ap.add_argument("-v", "--verbose", action="store_true")
    add_runtime_args(ap)
    a = ap.parse_args(argv)
    path = a.model_dir / "params.json"
    if a.synthetic and not path.exists():
        a.model_dir.mkdir(parents=True, exist_ok=True)
        quick_synthetic_params().save(path)
    params = load_params(path)
    if not isinstance(params, PanelExperimentParams):
        raise SystemExit(f"{path} is not a panel experiment (\"pipeline\": \"panel\")")
    check_test_once(a.model_dir, a.split, a.force)
    runtime = runtime_from(a)
    set_logger(a.model_dir / f"train_{a.split}.log", a.verbose)
    setup = experiment.prepare(params, a.split, runtime)
    train_panel(a.model_dir, params, a.split, runtime, a.force, a.verbose, setup=setup)
    return evaluate_panel(a.model_dir, params, a.split, runtime, a.force, a.verbose, setup=setup)


if __name__ == "__main__":
    main()
