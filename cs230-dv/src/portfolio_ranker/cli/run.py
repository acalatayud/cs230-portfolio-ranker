"""Train and evaluate in one command, from flags instead of a params.json (quick checks).

  python -m portfolio_ranker --synthetic                    # fake data, no internet: checks the code runs
  python -m portfolio_ranker --ranker --published           # real data, validation split
  python -m portfolio_ranker --ranker --ranker-ablations    # + one ablation per ranker component

Writes params.json from the flags into --model-dir, then runs train.py and evaluate.py on it. For reported
experiments, write the params.json yourself and use train.py / evaluate.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ..config import EXPERIMENTS_DIR
from ..evaluation.stats import Comparison
from ..params import DataParams, ExperimentParams, ForecastParams, RankerParams
from . import evaluate, train


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="portfolio_ranker", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="fake data, to test the pipeline offline")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--use-news", action="store_true", help="add news features from <data-dir>/news_sentiment.pkl")
    ap.add_argument("--no-lstm", action="store_true", help="skip the LSTM baseline")
    ap.add_argument("--no-mv", action="store_true", help="skip the Markowitz baselines (slowest)")
    ap.add_argument("--ranker", action="store_true", help="train and evaluate the goal-conditioned rankers; "
                    "also evaluates every strategy on unseen (gamma 5, 26) and loss-averse investors")
    ap.add_argument("--ranker-ablations", action="store_true", help="also train one ablation per ranker component")
    ap.add_argument("--published", action="store_true",
                    help="add the published learned-portfolio baselines (DeepPPP, Zhang et al. LSTM)")
    ap.add_argument("--ranker-seeds", type=int, default=3)
    ap.add_argument("--ranker-epochs", type=int, default=40)
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--model-dir", type=Path, default=None,
                    help="experiment directory (default: experiments/quick_run or experiments/synthetic_run)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def params_from_args(args: argparse.Namespace) -> ExperimentParams:
    return ExperimentParams(
        seed=args.seed, published=args.published,
        data=DataParams(synthetic=args.synthetic, use_news=args.use_news, data_dir=str(args.data_dir)),
        forecast=ForecastParams(use_lstm=not args.no_lstm, include_markowitz=not args.no_mv),
        ranker=RankerParams(enabled=args.ranker, ablations=args.ranker_ablations, seeds=args.ranker_seeds,
                            max_epochs=args.ranker_epochs))


def main(argv: list[str] | None = None) -> Comparison:
    args = parse_args(argv)
    model_dir = args.model_dir or EXPERIMENTS_DIR / ("synthetic_run" if args.synthetic else "quick_run")
    model_dir.mkdir(parents=True, exist_ok=True)
    params_from_args(args).save(model_dir / "params.json")
    verbose = ["-v"] if args.verbose else []
    train.main(["--model_dir", str(model_dir), *verbose])
    return evaluate.main(["--model_dir", str(model_dir), "--split", args.split, "--force", *verbose])


if __name__ == "__main__":
    main()
