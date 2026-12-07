"""CE differences with 95% block-bootstrap intervals reported in the milestone (Table 3), on validation.

Strategy names in the result files -> milestone names:
  markowitz -> Markowitz, historical means; plugin_const -> Markowitz, equal expected returns;
  plugin_gru_news_risk -> Markowitz + our risk forecasts (main baseline);
  plugin_gru_news_alpha -> + our return forecasts; ranker_sigma_gru_news -> ranker on the main baseline;
  ranker_v0 -> ranker on equal-returns Markowitz. Ranker seeds are averaged week by week.
After the milestone: ranker_v1_sigma_gru_news -> constrained ranker on the main baseline (see ranker.py);
ranker_linear_sigma_gru_news -> the same with a linear correction, stopped on held-out training weeks.
"""
import glob

import pandas as pd

import common as C

PAIRS = [('plugin_gru_news_risk', 'plugin_const'), ('plugin_gru_news_risk', 'markowitz'),
         ('plugin_gru_news_alpha', 'plugin_gru_news_risk'), ('ranker_sigma_gru_news', 'plugin_gru_news_risk'),
         ('ranker_v0', 'plugin_const'), ('plugin_const', 'markowitz'),
         ('ranker_v1_sigma_gru_news', 'plugin_gru_news_risk'),
         ('ranker_linear_sigma_gru_news', 'plugin_gru_news_risk'),
         ('ranker_expo_sigma_gru_news', 'plugin_gru_news_risk'),
         ('ranker_linexpo_sigma_gru_news', 'plugin_gru_news_risk')]


def load():
    df = pd.concat([pd.read_parquet(f) for f in glob.glob('data/processed/results/*_val.parquet')], ignore_index=True)
    for pre in sorted(set(df.strategy.str.extract(r'^(ranker\w*)_s\d+$')[0].dropna())):
        rk = df.strategy.str.fullmatch(pre + r'_s\d+')
        avg = df[rk].groupby(['gamma', 'week'], as_index=False)[['U', 'turnover']].mean()
        avg['strategy'] = pre
        df = pd.concat([df[~rk], avg], ignore_index=True)
    return df


def main():
    df = load()
    ce = df.groupby(['strategy', 'gamma']).U.mean().mul(5200).unstack()
    print('CE, %/yr'), print(ce.round(1).to_string())
    for s, ref in PAIRS:
        if not {s, ref} <= set(df.strategy):
            continue
        out = []
        for g in C.GAMMAS:
            r = df[(df.strategy == ref) & (df.gamma == g)].sort_values('week').U.to_numpy()
            u = df[(df.strategy == s) & (df.gamma == g)].sort_values('week').U.to_numpy()
            m, lo, hi = C.block_bootstrap_diff(u, r)
            out.append(f'{100 * m:+.1f} [{100 * lo:.0f}, {100 * hi:.0f}]')
        print(f'{s} vs {ref}: ' + ' | '.join(out))


if __name__ == '__main__':
    main()
