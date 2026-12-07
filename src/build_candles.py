"""Same-day candle ratios for the forecasters' raw-window inputs (forecaster.py --inputs raw | both).

Output: data/processed/panel/candle.npz with (D, T) float32 arrays on the panel's days and tickers:
  oc = log(open / close), hc = log(high / close), lc = log(low / close)      (0 where the day has no valid row)
Every ratio uses prices of one day only, so the split adjustment of the files cancels and nothing depends on the
download date. The forecaster rebuilds each 60-day price path from these ratios and the panel's daily returns
(which already have the splice dates removed), relative to the last close of the window.
"""
import sys

import numpy as np
import pandas as pd

import common as C


def main():
    P = C.load_panel()
    D, T = P.ret.shape
    px = pd.read_parquet('data/processed/prices/prices.parquet', columns=['ticker', 'date', 'open', 'high', 'low', 'close'])
    px = px[px.ticker.isin(set(P.tickers)) & px.date.isin(P.days)]
    r = pd.Series(np.arange(D), index=P.days)[px.date].to_numpy()
    c = pd.Series(np.arange(T), index=P.tickers)[px.ticker.astype(str)].to_numpy()
    o, h, l, cl = (px[k].to_numpy(float) for k in ('open', 'high', 'low', 'close'))
    ok = (o > 0) & (h > 0) & (l > 0) & (cl > 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        hc = np.clip(np.where(ok, np.log(h / cl), 0), 0, 1)           # the close lies inside [low, high]
        lc = np.clip(np.where(ok, np.log(l / cl), 0), -1, 0)
        oc = np.clip(np.where(ok, np.log(o / cl), 0), lc, hc)         # and so does the open
    out = {}
    for name, v in (('oc', oc), ('hc', hc), ('lc', lc)):
        a = np.zeros((D, T), np.float32)
        a[r, c] = v
        out[name] = a * P.valid                                       # days without a valid return carry no candle
    np.savez_compressed('data/processed/panel/candle.npz', **out)
    rng = out['hc'] - out['lc']
    v = P.valid > 0
    print(f'rows={len(px):,} open/high/low missing or <= 0: {1 - ok.mean():.4%}; '
          f'mean |hc - lc - logrange| on valid days: {np.abs(rng - P.logrange)[v].mean():.2e}; '
          f'mean |oc|: {np.abs(out["oc"])[v].mean():.4f}, share of valid days with open == close: '
          f'{(out["oc"][v] == 0).mean():.3f}', file=sys.stderr)


if __name__ == '__main__':
    main()
