"""Build the weekly decision panel used by every model and baseline.

Inputs: data/processed/prices/prices.parquet, data/processed/edgar/ticker_map.parquet, data/raw/fred/DFF.csv.
Output: data/processed/panel/panel.npz with
  days (D,), tickers (T,)                    trading calendar (SPY's) and common-stock tickers
  ret, logrange, logdv, valid (D, T) float32 daily arrays (ret NaN -> 0 with valid=0)
  spy_ret (D,), rf (D,)                      SPY daily return and daily risk-free (DFF lagged one day)
  dec_idx (W,)                               day index of each weekly decision (last trading day of the week)
  univ (W, N)                                ticker indices of the N stocks in the universe at each decision
Universe at decision t (information up to t only): common stock per EDGAR, a row on day t, >= 240 valid
returns in the last 252 days, then the top N by median 60-day dollar volume.
"""
import sys

import numpy as np
import pandas as pd

N = 500
EXCLUDE_SIC = {'', '6221', '6770'}
START, END = '2009-01-01', '2023-12-28'


def main():
    m = pd.read_parquet('data/processed/edgar/ticker_map.parquet')
    common = set(m[(m.entity_type == 'operating') & ~m.sic.fillna('').isin(EXCLUDE_SIC)].ticker)
    px = pd.read_parquet('data/processed/prices/prices.parquet',
                         columns=['ticker', 'date', 'high', 'low', 'close', 'volume', 'ret'])
    px['ticker'] = px['ticker'].astype(str)
    spy = px[px.ticker == 'SPY'].set_index('date')
    days = spy.index[(spy.index >= START) & (spy.index <= END)]
    px = px[px.ticker.isin(common) & px.date.isin(days)]
    tickers = np.array(sorted(px.ticker.unique()))
    D, T = len(days), len(tickers)
    di = pd.Series(np.arange(D), index=days)
    ti = pd.Series(np.arange(T), index=tickers)
    r, c = di[px.date].to_numpy(), ti[px.ticker].to_numpy()

    def wide(values):
        a = np.full((D, T), np.nan, np.float32)
        a[r, c] = values
        return a

    ret = wide(px.ret.to_numpy())
    logrange = wide(np.log(px.high / px.low).clip(0, 1).to_numpy())
    dv = (px.close * px.volume).to_numpy()
    logdv = wide(np.log(np.where(dv > 0, dv, np.nan)))
    has_row = wide(np.ones(len(px)))
    valid = np.isfinite(ret).astype(np.float32)

    spy_ret = spy.ret.reindex(days).fillna(0).to_numpy(np.float32)
    dff = pd.read_csv('data/raw/fred/DFF.csv', na_values=['.', ''])
    dff = dff.set_index(pd.to_datetime(dff.observation_date))['DFF'].ffill()
    rf = (dff.shift(1).reindex(days, method='ffill') / 100 / 252).fillna(0).to_numpy(np.float32)

    # weekly decisions: last trading day of each ISO week, with 252 days of history and 5 days ahead
    wk = pd.Series(days.isocalendar().year.astype(str) + '-' + days.isocalendar().week.astype(str), index=days)
    last = ~wk.duplicated(keep='last').to_numpy()
    dec_idx = np.where(last)[0]
    dec_idx = dec_idx[(dec_idx >= 252) & (dec_idx + 5 < D)]

    dv60 = pd.DataFrame(logdv).rolling(60, min_periods=40).median().to_numpy()
    nvalid = pd.DataFrame(valid).rolling(252).sum().to_numpy()
    univ = np.zeros((len(dec_idx), N), np.int32)
    for w, t in enumerate(dec_idx):
        ok = (has_row[t] == 1) & (nvalid[t] >= 240) & np.isfinite(dv60[t])
        cand = np.where(ok)[0]
        univ[w] = cand[np.argsort(-dv60[t, cand])[:N]]

    np.savez_compressed('data/processed/panel/panel.npz', days=days.to_numpy().astype('datetime64[D]'),
                        tickers=tickers, ret=np.nan_to_num(ret), logrange=np.nan_to_num(logrange),
                        logdv=logdv, valid=valid, spy_ret=spy_ret, rf=rf, dec_idx=dec_idx, univ=univ)
    print(f'days={D} tickers={T} weeks={len(dec_idx)} '
          f'{days[dec_idx[0]].date()}..{days[dec_idx[-1]].date()} '
          f'univ_unique={len(np.unique(univ))}', file=sys.stderr)


if __name__ == '__main__':
    main()
