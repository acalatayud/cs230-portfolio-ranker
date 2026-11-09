"""Score every unique headline with FinBERT (data/raw/finbert, ProsusAI/finbert; id2label 0 positive,
1 negative, 2 neutral) and aggregate to daily per-ticker news features on the panel's trading calendar.

No look-ahead: timestamps are dates only, so news dated D is assigned to the first trading day strictly after D
(usable from that day's open; our decisions are at the close).
Outputs: data/processed/news/title_scores.parquet (title, p_pos, p_neg) and data/processed/panel/news.npz with
(D, T) arrays: sent (mean p_pos - p_neg, 0 if none), lcount (log1p number of articles), has (0/1).
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import common as C

FINBERT = 'data/raw/finbert'
SCORES = 'data/processed/news/title_scores.parquet'


def score_titles(titles, bs=1024, max_len=64):
    tok = AutoTokenizer.from_pretrained(FINBERT)
    model = AutoModelForSequenceClassification.from_pretrained(FINBERT).cuda().half().eval()
    order = np.argsort([len(t) for t in titles])
    out = np.zeros((len(titles), 3), np.float32)
    t0 = time.time()
    with torch.no_grad():
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]
            enc = tok([titles[i] for i in idx], padding=True, truncation=True, max_length=max_len,
                      return_tensors='pt').to('cuda')
            out[idx] = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
            if k % (200 * bs) == 0:
                print(f'{k:,}/{len(order):,} {time.time() - t0:.0f}s', file=sys.stderr, flush=True)
    return out


def main():
    news = pd.read_parquet('data/processed/news/headlines.parquet')
    if not os.path.exists(SCORES):
        titles = news.title.unique().tolist()
        p = score_titles(titles)
        pd.DataFrame({'title': titles, 'p_pos': p[:, 0], 'p_neg': p[:, 1]}).to_parquet(SCORES, index=False)
    sc = pd.read_parquet(SCORES)
    news = news.merge(sc, on='title', how='left')
    news['s'] = news.p_pos - news.p_neg

    P = C.load_panel()
    days = P.days
    k = np.searchsorted(days.values, news.date.values, side='right')     # first trading day strictly after D
    ti = pd.Series(np.arange(len(P.tickers)), index=P.tickers)
    ok = (k < len(days)) & news.ticker.isin(ti.index).to_numpy()
    g = pd.DataFrame({'d': k[ok], 't': ti[news.ticker[ok]].to_numpy(), 's': news.s.to_numpy()[ok]})
    agg = g.groupby(['d', 't']).s.agg(['mean', 'size']).reset_index()
    D, T = len(days), len(P.tickers)
    sent, lcount, has = (np.zeros((D, T), np.float32) for _ in range(3))
    sent[agg.d, agg.t] = agg['mean']
    lcount[agg.d, agg.t] = np.log1p(agg['size'])
    has[agg.d, agg.t] = 1
    np.savez_compressed('data/processed/panel/news.npz', sent=sent, lcount=lcount, has=has)
    U = np.unique(P.univ)
    print(f'matched rows={ok.sum():,} of {len(news):,}; stock-days with news={int(has.sum()):,}; '
          f'universe stock-day coverage by year:', file=sys.stderr)
    yrs = days.year.to_numpy()
    for y in range(2010, 2024):
        m = yrs == y
        print(y, f'{has[m][:, U].mean():.3f}', file=sys.stderr)


if __name__ == '__main__':
    main()
