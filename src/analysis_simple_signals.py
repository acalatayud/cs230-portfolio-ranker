"""Weekly rank IC of classic return signals (Table 2 caption): short-term reversal, 12-1 month momentum,
low volatility and 1-month momentum, against the next 5-day log return, on the train and validation weeks.
"""
import numpy as np
from scipy.stats import spearmanr

import common as C


def signals(P, w):
    t, u = P.dec_idx[w], P.univ[w]
    lg = np.log1p(np.clip(P.ret[t - 251:t + 1][:, u], -0.3, 0.3))
    return {'reversal (-last week)': -lg[-5:].sum(0), 'momentum 12-1m': lg[:-21].sum(0),
            'low vol (-60d vol)': -lg[-60:].std(0), '1-month momentum': lg[-21:].sum(0)}


def main():
    P = C.load_panel()
    for split in ('train', 'val'):
        ws = P.weeks(split)
        res = {}
        for w in ws:
            t, u = P.dec_idx[w], P.univ[w]
            y = np.log1p(P.ret[t + 1:t + 6][:, u]).sum(0)
            for k, v in signals(P, w).items():
                res.setdefault(k, []).append(spearmanr(v, y)[0])
        print(f'== {split} ({len(ws)} weeks)')
        for k, v in res.items():
            v = np.array(v)
            print(f'  {k:24s} IC {v.mean():+.4f}  t {v.mean() / v.std() * np.sqrt(len(v)):+.2f}')


if __name__ == '__main__':
    main()
