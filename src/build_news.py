"""Extract ticker-tagged news headlines from FNSPID (streamed; the 22 GB file is larger than RAM).

Input: data/raw/fnspid/nasdaq_exteral_data.csv (nasdaq.com rows plus every row of All_external.csv).
Output: data/processed/news/headlines.parquet with ticker, date (publication date; ~all timestamps are dates
only), title, nasdaq (row from nasdaq.com), deduplicated on (ticker, date, title).
"""
import sys

import pandas as pd

RAW = 'data/raw/fnspid/nasdaq_exteral_data.csv'
OUT = 'data/processed/news/headlines.parquet'


def main():
    parts, n = [], 0
    for c in pd.read_csv(RAW, usecols=['Unnamed: 0', 'Date', 'Article_title', 'Stock_symbol'], dtype=str,
                         chunksize=500_000):
        n += len(c)
        c = c.dropna(subset=['Stock_symbol', 'Date', 'Article_title'])
        parts.append(pd.DataFrame({'ticker': c.Stock_symbol.str.strip().str.upper(),
                                   'date': pd.to_datetime(c.Date.str[:10], errors='coerce'),
                                   'title': c.Article_title.str.strip(),
                                   'nasdaq': c['Unnamed: 0'].notna()}))
    df = pd.concat(parts, ignore_index=True).dropna(subset=['date'])
    tagged = len(df)
    df = df[df.title.str.len() > 0].drop_duplicates(['ticker', 'date', 'title'])
    df.to_parquet(OUT, index=False)
    print(f'rows={n:,} tagged={tagged:,} dedup={len(df):,} unique_titles={df.title.nunique():,} '
          f'nasdaq={df.nasdaq.mean():.3f} dates={df.date.min().date()}..{df.date.max().date()}', file=sys.stderr)


if __name__ == '__main__':
    main()
