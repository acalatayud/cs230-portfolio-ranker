"""Collect validation results into tables: CE per gamma, and paired dCE vs plugin_const with 95% block-bootstrap CIs.

Writes data/processed/results/val_table.csv and val_delta.csv (CE in annualized units; x100 = %/yr).
"""
import glob

import numpy as np
import pandas as pd

import common as C

OUT = 'data/processed/results'
REF = 'plugin_const'                # Markowitz with equal expected returns
ORDER = ['cash', 'spy_cash', 'ew', 'ew_cash', 'markowitz', 'plugin_const',
         'plugin_gru', 'plugin_lstm', 'plugin_transformer', 'plugin_cnn',
         'plugin_gru_risk', 'plugin_lstm_risk', 'plugin_transformer_risk', 'plugin_cnn_risk',
         'plugin_linear_alpha', 'plugin_gru_alpha', 'plugin_lstm_alpha', 'plugin_transformer_alpha',
         'plugin_cnn_alpha',
         'plugin_gru_news_risk', 'plugin_lstm_news_risk', 'plugin_transformer_news_risk', 'plugin_cnn_news_risk',
         'plugin_gru_news_alpha', 'plugin_lstm_news_alpha', 'plugin_transformer_news_alpha', 'plugin_cnn_news_alpha',
         'ranker_v0', 'ranker_sigma_gru_news', 'ranker_v1_sigma_gru_news']


def main():
    files = [f for f in glob.glob(f'{OUT}/*_val.parquet')]
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    for pre in sorted(set(df.strategy.str.extract(r'^(ranker\w*)_s\d+$')[0].dropna())):   # average each ranker's
        rk = df.strategy.str.fullmatch(pre + r'_s\d+')                                     # seeds week by week
        if rk.any():
            avg = df[rk].groupby(['gamma', 'week', 'date'], as_index=False)[['R', 'U', 'rf', 'turnover', 'invested',
                                                                               'n_pos']].mean()
            avg['strategy'] = pre
            df = pd.concat([df[~rk], avg], ignore_index=True)
    ce = df.groupby(['strategy', 'gamma']).U.mean().mul(52).unstack('gamma')
    ce = ce.reindex([s for s in ORDER if s in ce.index] + [s for s in ce.index if s not in ORDER])
    ce.to_csv(f'{OUT}/val_table.csv')
    rows = []
    for g in C.GAMMAS:
        ref = df[(df.strategy == REF) & (df.gamma == g)].sort_values('week').U.to_numpy()
        for s in ce.index:
            u = df[(df.strategy == s) & (df.gamma == g)].sort_values('week').U.to_numpy()
            m, lo, hi = C.block_bootstrap_diff(u, ref)
            rows.append(dict(strategy=s, gamma=g, dCE=m, lo=lo, hi=hi))
    dl = pd.DataFrame(rows)
    dl.to_csv(f'{OUT}/val_delta.csv', index=False)
    print((100 * ce).round(1).to_string())
    print(dl.assign(**{c: (100 * dl[c]).round(1) for c in ('dCE', 'lo', 'hi')}).pivot(
        index='strategy', columns='gamma', values=['dCE', 'lo', 'hi']).reindex(ce.index).to_string())


if __name__ == '__main__':
    main()
