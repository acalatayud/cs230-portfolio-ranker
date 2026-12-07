"""Download (and cache) raw data: daily prices/volume from Yahoo Finance and
market indicators from FRED. `make_synthetic` creates fake data with the same
shape, only for checking that the code runs without internet access.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_DIR, END, FRED_SERIES, MARKET, SEED, START, UNIVERSE

log = logging.getLogger(__name__)


def _cached(name, build, data_dir: Path = DATA_DIR):
    """Load data_dir/name if it exists, otherwise build it and save it."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / name
    if path.exists():
        return pd.read_pickle(path)
    obj = build()
    pd.to_pickle(obj, path)
    return obj


def download_prices(tickers, start=START, end=END):
    """Split- and dividend-adjusted daily close prices and volume."""
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, group_by="column", threads=True)
    close, volume = raw["Close"], raw["Volume"]
    missing = [t for t in tickers if t not in close.columns or close[t].isna().all()]
    if missing:
        log.warning("no price data for %s", missing)
    return {"close": close.sort_index(), "volume": volume.sort_index()}


def download_fred(series=FRED_SERIES):
    """Daily FRED series via the public CSV endpoint (no API key)."""
    cols = []
    for sid, name in series.items():
        df = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}")
        df.columns = ["date", name]                      # first column is the date
        df["date"] = pd.to_datetime(df["date"])
        df[name] = pd.to_numeric(df[name], errors="coerce")  # FRED uses "." for missing
        cols.append(df.set_index("date")[name])
    return pd.concat(cols, axis=1).sort_index()


def load_data(synthetic: bool = False, data_dir: Path = DATA_DIR):
    """Return (close, volume, fred) as date-indexed DataFrames."""
    if synthetic:
        return make_synthetic()
    tickers = list(UNIVERSE) + [MARKET]
    prices = _cached("prices.pkl", lambda: download_prices(tickers), data_dir)
    fred = _cached("fred.pkl", download_fred, data_dir)
    missing = {sid: name for sid, name in FRED_SERIES.items() if name not in fred.columns}
    if missing:                                          # cache made with an older FRED_SERIES
        fred = fred.join(download_fred(missing), how="outer")
        pd.to_pickle(fred, data_dir / "fred.pkl")
    return prices["close"], prices["volume"], fred


def make_synthetic(seed=SEED):
    """Fake market with a market factor, sector factors and a weak, learnable
    short-term reversal, so models have something (small) to find."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(START, END, inclusive="left")
    n = len(dates)
    tickers = list(UNIVERSE)
    sectors = sorted(set(UNIVERSE.values()))
    mkt = rng.normal(0.0003, 0.010, n)
    sec = {s: rng.normal(0, 0.006, n) for s in sectors}
    rets = {}
    for t in tickers:
        beta = rng.uniform(0.6, 1.4)
        idio = rng.normal(0, 0.012, n)
        r = beta * mkt + sec[UNIVERSE[t]] + idio
        # weak reversal: part of last week's move is undone this week
        past5 = pd.Series(r).rolling(5).sum().shift(1).fillna(0).to_numpy()
        rets[t] = r - 0.03 * past5
    rets[MARKET] = mkt
    r = pd.DataFrame(rets, index=dates)
    close = 100 * np.exp(r.cumsum())
    volume = pd.DataFrame(rng.lognormal(15, 0.3, size=close.shape), index=dates, columns=close.columns)
    vol20 = pd.Series(mkt, index=dates).rolling(20).std().bfill()
    fred = pd.DataFrame({
        "vix": 10 + 1000 * vol20,
        "t10y": 3 + np.cumsum(rng.normal(0, 0.02, n)),
        "fedfunds": np.clip(1.5 + np.cumsum(rng.normal(0, 0.02, n)), 0, None),
    }, index=dates)
    return close, volume, fred
