"""Build a cleaned daily price panel from FNSPID full_history.zip.

Output: data/processed/prices/prices.parquet with one row per (ticker, date) from 2008-01-01 on:
ticker, date, open, high, low, close, adj_close, volume, lower_vintage, ret (daily simple return from adj_close).

Cleaning (see docs/summary.md, section 2):
- the 259 lowercase files are a separate download adjusted as of 2023; tickers are upper-cased and flagged.
- returns on the splice dates (2015-01-02, 2020-04-02, 2020-07-02, 2020-07-06) are set to NaN in the
  uppercase files, where the adjustment basis changes.
- non-positive prices are dropped; returns with |log return| > MAX_ABS_LOGRET are set to NaN (gross errors).
"""
import io
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd

RAW = 'data/raw/fnspid/full_history.zip'
OUT = 'data/processed/prices/prices.parquet'
START = '2008-01-01'
SPLICE_DATES = pd.to_datetime(['2015-01-02', '2020-04-02', '2020-07-02', '2020-07-06'])
MAX_ABS_LOGRET = 1.0


def load_one(name):
    with zipfile.ZipFile(RAW) as z:
        df = pd.read_csv(io.BytesIO(z.read(name)))
    df.columns = [c.strip().lower() for c in df.columns]
    stem = name.split('/')[-1][:-4]
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date'])
    df = df[df['date'] >= START].sort_values('date').drop_duplicates('date', keep='last')
    if df.empty:
        return None
    df = df.rename(columns={'adj close': 'adj_close'})
    for c in ['open', 'high', 'low', 'close', 'adj_close', 'volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df[(df['adj_close'] > 0) & (df['close'] > 0)]
    lower = stem != stem.upper()
    lr = np.log(df['adj_close']).diff()
    bad = lr.abs() > MAX_ABS_LOGRET
    if not lower:
        bad |= df['date'].isin(SPLICE_DATES)
    ret = np.expm1(lr)
    ret[bad] = np.nan
    df['ret'] = ret
    df['ticker'] = stem.upper()
    df['lower_vintage'] = lower
    df['n_bad'] = int(bad.sum())
    return df[['ticker', 'date', 'open', 'high', 'low', 'close', 'adj_close', 'volume', 'lower_vintage', 'ret',
               'n_bad']]


def main():
    with zipfile.ZipFile(RAW) as z:
        names = [i.filename for i in z.infolist()
                 if i.filename.startswith('full_history/') and i.filename.endswith('.csv')]
    with Pool(16) as p:
        parts = [d for d in p.map(load_one, names, chunksize=50) if d is not None]
    df = pd.concat(parts, ignore_index=True)
    n_bad = df.groupby('ticker')['n_bad'].first().sum()
    df = df.drop(columns='n_bad')
    df['ticker'] = df['ticker'].astype('category')
    df.to_parquet(OUT, index=False)
    print(f'files={len(names)} kept_tickers={df.ticker.nunique()} rows={len(df):,} '
          f'dates={df.date.min().date()}..{df.date.max().date()} nulled_returns={n_bad:,}', file=sys.stderr)


if __name__ == '__main__':
    main()
