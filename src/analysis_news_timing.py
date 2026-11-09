"""News-timing (leakage) test reported in the milestone, Findings (2).

Rank IC between a stock's mean FinBERT headline sentiment and its next-day return, over the train and validation
trading days (2010-01 to 2020-06), for universe stocks with news that day:
  news dated t   (same day): leaks after-close news into a decision made at the close of t
  news dated t-1 (our rule): the information actually available at the close of t
"""
import numpy as np
import pandas as pd

import common as C


def main():
    P = C.load_panel()
    n = pd.read_parquet('data/processed/news/headlines.parquet').merge(
        pd.read_parquet('data/processed/news/title_scores.parquet'), on='title')
    n['s'] = n.p_pos - n.p_neg
    ti = pd.Series(np.arange(len(P.tickers)), index=P.tickers)
    n = n[n.ticker.isin(ti.index)]
    di = pd.Series(np.arange(len(P.days)), index=P.days)
    n = n[n.date.isin(P.days)]
    g = n.groupby([n.date.map(di), n.ticker.map(ti)]).s.mean()
    S = np.full((len(P.days), len(P.tickers)), np.nan, np.float32)
    S[g.index.get_level_values(0), g.index.get_level_values(1)] = g.values
    U = np.zeros(len(P.tickers), bool)
    U[np.unique(P.univ)] = True

    def ic(lag, horizon):
        out = []
        lo, hi = P.dec_idx[P.weeks('train')[0]], P.dec_idx[P.weeks('val')[-1]]
        for t in range(lo, hi):
            s = S[t - lag]
            m = np.isfinite(s) & U
            if m.sum() < 30:
                continue
            y = P.ret[t + 1:t + 1 + horizon][:, m].sum(0)
            out.append(pd.Series(s[m]).corr(pd.Series(y), method='spearman'))
        a = np.array(out)
        return a.mean(), a.mean() / a.std() * np.sqrt(len(a)), len(a)

    print('news dated t   vs next-day return:  IC %.4f  t %.1f  days %d' % ic(0, 1))
    print('news dated t-1 vs next-day return:  IC %.4f  t %.1f  days %d' % ic(1, 1))
    print('news dated t-1 vs next 5 days:      IC %.4f  t %.1f  days %d' % ic(1, 5))


if __name__ == '__main__':
    main()
