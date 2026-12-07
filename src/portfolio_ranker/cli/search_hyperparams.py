"""Hyperparameter search (CS230): one child experiment per value, each trained with train.py.

  python search_hyperparams.py --parent_dir experiments/deviation_weight \
      --param ranker.certified.deviation_weight --values 0.1 0.5 1.0 [--evaluate val]

<parent_dir>/params.json is the starting point; every child gets a copy with the parameter changed, in
<parent_dir>/<param>_<value>/. Compare the children with synthesize_results.py --parent_dir <parent_dir>.
Choose on metrics_dev.json; --evaluate val is for reporting, never for choosing.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from ..params import ExperimentParams


def _value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main(argv: list[str] | None = None) -> list[Path]:
    ap = argparse.ArgumentParser(prog="search_hyperparams", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent_dir", "--parent-dir", type=Path, required=True)
    ap.add_argument("--param", required=True, help="dotted name, e.g. ranker.certified.lr")
    ap.add_argument("--values", nargs="+", required=True, help="JSON values, e.g. 0.001 true '\"linear\"'")
    ap.add_argument("--evaluate", choices=["val"], default=None, help="also evaluate each child on validation")
    args = ap.parse_args(argv)

    base = ExperimentParams.load(args.parent_dir / "params.json")
    children = []
    for raw in args.values:
        value = _value(raw)
        child = args.parent_dir / f"{args.param.split('.')[-1]}_{raw}"
        child.mkdir(parents=True, exist_ok=True)
        base.updated({args.param: value}).save(child / "params.json")
        subprocess.run([sys.executable, "-m", "portfolio_ranker.cli.train", "--model_dir", str(child)], check=True)
        if args.evaluate:
            subprocess.run([sys.executable, "-m", "portfolio_ranker.cli.evaluate", "--model_dir", str(child),
                            "--split", args.evaluate], check=True)
        children.append(child)
    return children


if __name__ == "__main__":
    main()
