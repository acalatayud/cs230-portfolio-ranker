"""Download and cache the raw data (Yahoo Finance prices and volume, FRED series) into the data directory,
build the features and report the rows in every split.

  python build_dataset.py                       # real data into data/
  python build_dataset.py --synthetic           # check the feature pipeline offline

News sentiment is optional and separate (FinBERT; a GPU helps):
  python -m portfolio_ranker.data.news --news data/<FNSPID news file>.csv
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ..config import DATA_DIR
from ..data.dataset import Dataset, load_market, prepare_data
from ..params import DataParams
from ..utils import set_logger

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> Dataset:
    ap = argparse.ArgumentParser(prog="build_dataset", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--use-news", action="store_true", help="also check <data-dir>/news_sentiment.pkl loads")
    args = ap.parse_args(argv)
    set_logger()
    market = load_market(DataParams(synthetic=args.synthetic, use_news=args.use_news, data_dir=str(args.data_dir)))
    ds = prepare_data(market, "test")
    close = market.close.sort_index()
    log.info("prices: %d tickers, %s to %s", close.shape[1], close.index[0].date(), close.index[-1].date())
    for split, part in ds.parts.items():
        if len(part):
            log.info("  %-10s %6d rows, %4d weeks, %s to %s", split, len(part), part["date"].nunique(),
                     part["date"].min().date(), part["date"].max().date())
    return ds


if __name__ == "__main__":
    main()
