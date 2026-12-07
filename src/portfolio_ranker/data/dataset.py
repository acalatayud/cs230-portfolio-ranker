"""The model-ready dataset: raw market data, features and the split tables.

Models are fit on train, selected on dev (2018) and refit on all pre-evaluation weeks ("full"); the random
train-dev weeks are for diagnostics only; validation and test never feed back into a choice.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..params import DataParams
from .features import (
    MARKET_FEATURES,
    NEWS_FEATURES,
    RISK_FEATURES,
    TAB_FEATURES,
    build_dataset,
    cash_rate,
    cross_sectional_rank,
    normalize,
)
from .sources import load_data

log = logging.getLogger(__name__)

FIT_SPLITS = ["train", "train_dev", "dev"]
HISTORY = "pretrain"                     # 2005-2009: extra history for the risk model and the ranker only


@dataclass
class Market:
    """Raw daily inputs: prices, volume, FRED series, the daily cash return and (optional) news sentiment."""
    close: pd.DataFrame
    volume: pd.DataFrame
    fred: pd.DataFrame
    rf: pd.Series
    sentiment: dict | None = None


def load_market(params: DataParams) -> Market:
    close, volume, fred = load_data(synthetic=params.synthetic, data_dir=Path(params.data_dir))
    sentiment = pd.read_pickle(Path(params.data_dir) / "news_sentiment.pkl") if params.use_news else None
    return Market(close, volume, fred, cash_rate(fred, close.sort_index().index), sentiment)


@dataclass
class Dataset:
    rows: pd.DataFrame
    daily: pd.DataFrame
    parts: dict[str, pd.DataFrame]
    eval_split: str | None
    price_cols: list[str]
    news_cols: list[str]
    risk_cols: list[str]
    full: pd.DataFrame = field(init=False)  # all pre-evaluation weeks

    def __post_init__(self):
        self.full = pd.concat([self.parts[s] for s in FIT_SPLITS], ignore_index=True)

    @property
    def train(self) -> pd.DataFrame:
        return self.parts["train"]

    @property
    def dev(self) -> pd.DataFrame:
        return self.parts["dev"]

    @property
    def ev(self) -> pd.DataFrame:
        if self.eval_split is None:
            raise ValueError("this dataset was built without an evaluation split (training only)")
        return self.parts[self.eval_split]

    @property
    def mu_market(self) -> float:
        """No-skill expected weekly return of a stock (training-period mean)."""
        return float(self.full["fwd_ret"].mean())


def prepare_data(market: Market, eval_split: str | None = None) -> Dataset:
    """eval_split None: training only (the evaluation weeks are not exposed)."""
    rows, daily = build_dataset(market.close, market.volume, market.fred, market.sentiment)
    stock_feats = TAB_FEATURES + (NEWS_FEATURES if market.sentiment is not None else [])
    rows = cross_sectional_rank(rows, stock_feats)
    rows = normalize(rows, MARKET_FEATURES + RISK_FEATURES)
    price_cols = [f"{c}_cs" for c in TAB_FEATURES] + [f"{c}_z" for c in MARKET_FEATURES]
    splits = [HISTORY] + FIT_SPLITS + ([eval_split] if eval_split else [])
    ds = Dataset(rows=rows, daily=daily,
                 parts={s: rows[rows["split"] == s].reset_index(drop=True) for s in splits},
                 eval_split=eval_split, price_cols=price_cols,
                 news_cols=price_cols + [f"{c}_cs" for c in NEWS_FEATURES],
                 risk_cols=[f"{c}_z" for c in RISK_FEATURES])
    log.info("[data] rows per split: %s | stocks: %d | weeks: %d", rows["split"].value_counts().to_dict(),
             rows["ticker"].nunique(), rows["date"].nunique())
    return ds
