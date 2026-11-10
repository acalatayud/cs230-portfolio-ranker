"""Command line entry point.

  python -m cs230_baselines --synthetic        # quick check with fake data (no internet)
  python -m cs230_baselines                    # real data, evaluated on the validation split
  python -m cs230_baselines --use-news         # add FinBERT news features (run news_sentiment first)
  python -m cs230_baselines --split test       # final evaluation only, once at the end

(`cs230-baselines` is the same command once the package is installed.)
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import pandas as pd

from . import pipeline, reporting
from .config import DATA_DIR, RESULTS_DIR, SEED
from .data import load_data
from .features import cash_rate
from .goals import GOALS
from .utils import fingerprint, set_seed, setup_logging, write_manifest

log = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="cs230-baselines", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="fake data, to test the pipeline offline")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--use-news", action="store_true", help="add news features from <data-dir>/news_sentiment.pkl")
    ap.add_argument("--no-lstm", action="store_true", help="skip the LSTM baseline")
    ap.add_argument("--no-mv", action="store_true", help="skip the Markowitz baselines (slowest)")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("-v", "--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> pipeline.Comparison:
    args = parse_args(argv)
    setup_logging(args.verbose)
    set_seed(args.seed)
    started = time.time()

    close, volume, fred = load_data(synthetic=args.synthetic, data_dir=args.data_dir)
    rf = cash_rate(fred, close.sort_index().index)
    sentiment = pd.read_pickle(args.data_dir / "news_sentiment.pkl") if args.use_news else None

    ds = pipeline.prepare_data(close, volume, fred, sentiment, args.split)
    risk = pipeline.fit_risk_model(ds)
    returns = pipeline.fit_return_models(ds, use_news=args.use_news, use_lstm=not args.no_lstm)
    diagnostics = pipeline.diagnostics_table(risk, returns, args.split)
    runs = pipeline.build_strategies(ds, returns, close, rf, include_mv=not args.no_mv)
    per_goal, weekly = pipeline.run_backtests(runs, ds, returns, risk, close, rf, GOALS)
    comparison = pipeline.compare(per_goal, weekly, returns, GOALS, args.split)

    out = reporting.output_dir(args.results_dir, args.split, args.synthetic)
    reporting.save_tables(out, {"forecasters": returns.table, "risk_forecasters": risk.table,
                                "diagnostics": diagnostics, "per_goal": per_goal}, comparison)
    write_manifest(out, vars(args), fingerprint(close, volume, fred), started,
                   extra={"best_forecaster": returns.best, "dev_ic": returns.dev_ic})
    reporting.log_headline(comparison)
    if args.synthetic:
        log.info("\nNOTE: synthetic data. These numbers only show the code runs; never report them.")
    log.info("\nSaved to %s/  (%.0fs)", out, time.time() - started)
    return comparison


if __name__ == "__main__":
    main()
