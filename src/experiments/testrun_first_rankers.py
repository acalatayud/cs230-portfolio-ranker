"""Table of the EXPERIMENTS.md rankers on the test weeks (testrun.py run-orig), ranked.

    python src/experiments/testrun_first_rankers.py     prints and writes data/processed/results/report_first_rankers_test.csv
CE in % per year on own holdings, 2021-01-08..2023-11-24, mean of the seeds' portfolios; differences against the
main baseline with 95% paired block-bootstrap intervals; loss-averse rankers are scored, like their baseline,
with U - 0.1 x the week's daily losses. The validation column is the same weights on 2019-01..2020-06: for the
section 5 ablation, the retrained models' own epoch-30 number on the baseline's holdings (they reproduce the table of
EXPERIMENTS.md to 0.1-0.3, except the residual network: -3.7 here, -6.4 there); for the others, EXPERIMENTS.md's
own-holdings validation result.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.argv = sys.argv[:1]

import numpy as np
import pandas as pd

import common as C
import folds as FD

U = f'{FD.EXP_OUT}/testrun/units'
TEST0 = pd.Timestamp(C.SPLITS['test'][0])
G = (3, 9, 18, 35)
# name: (label, EXPERIMENTS.md section, validation CE minus baseline in pp/yr as reported there, how it was measured)
ROWS = {
    'ranker_v0curves_sigma_gru_news': ('Milestone ranker (v0): MLP 2x64 mix + learned cash head, soft cap', '2', -70.5, 'own, val'),
    'ranker_v1_sigma_gru_news': ('Ranker v1: MLP 2x64, constraints built in, early-stopped (kept epoch 0)', '4', 0.0, 'own, val'),
    'ablation_last/linear': ('Linear mix', '5', 1.79, 'base, val, ep 30'),
    'ablation_last/mlp2': ('MLP 2 layers of 2', '5', 1.06, 'base, val, ep 30'),
    'ablation_last/mlp4': ('MLP 2 layers of 4', '5', 0.94, 'base, val, ep 30'),
    'ablation_last/mlp8': ('MLP 2 layers of 8', '5', -0.93, 'base, val, ep 30'),
    'ablation_last/mlp16': ('MLP 2 layers of 16', '5', -4.07, 'base, val, ep 30'),
    'ablation_last/mlp32': ('MLP 2 layers of 32', '5', -6.59, 'base, val, ep 30'),
    'ablation_last/mlp64': ('MLP 2 layers of 64', '5', -7.18, 'base, val, ep 30'),
    'ablation_last/res64x4': ('Residual MLP, 4 blocks of 64', '5', -3.74, 'base, val, ep 30'),
    'ablation_last/mlp64_wd0.01': ('MLP 2x64, weight decay 0.01', '5', -1.05, 'base, val, ep 30'),
    'ablation_last/mlp64_wd0.1': ('MLP 2x64, weight decay 0.1', '5', -0.01, 'base, val, ep 30'),
    'ablation_last/mlp64_b0.3': ('MLP 2x64, bound 0.3', '5', -1.81, 'base, val, ep 30'),
    'ablation_last/mlp64_b3': ('MLP 2x64, bound 3', '5', -8.95, 'base, val, ep 30'),
    'ranker_linear_sigma_gru_news': ('Linear ranker, early-stopped on train-dev', '6', 0.08, 'own, val'),
    'ranker_expo_sigma_gru_news': ('Exposure rule only (2 numbers)', '11', 0.65, 'own, val'),
    'ranker_linexpo_sigma_gru_news': ('Exposure rule + linear mix', '11', 2.38, 'own, val'),
    'ranker_expo_la_sigma_gru_news': ('Exposure rule only, loss-averse', '12', 4.63, 'own, val'),
    'ranker_linexpo_la_sigma_gru_news': ('Exposure rule + linear mix, loss-averse', '12', 4.53, 'own, val'),
}


def load(path):
    d = pd.read_parquet(path)
    return d[d.date >= TEST0].sort_values('week')


def main():
    base = {g: load(f'{U}/base__test__g{g}.parquet') for g in G}
    out = []
    for name, (label, sec, val, how) in ROWS.items():
        fs = {g: f"{U}/orig.{name.replace('/', '.')}__test__g{g}.parquet" for g in G}
        if not all(os.path.exists(f) for f in fs.values()):
            continue
        d = {g: load(f) for g, f in fs.items()}
        k = float(d[3].kappa.iloc[0])
        s = pd.DataFrame({g: (d[g].U - k * d[g].dloss).to_numpy() for g in G})
        b = pd.DataFrame({g: (base[g].U - k * base[g].dloss).to_numpy() for g in G})
        m, lo, hi = C.block_bootstrap_diff(s.mean(axis=1).to_numpy(), b.mean(axis=1).to_numpy())
        rec = dict(model=label, section=sec, params=int(d[3].params.iloc[0]), kappa=k, ce=5200 * s.mean(axis=1).mean(),
                   base=5200 * b.mean(axis=1).mean(), d=100 * m, lo=100 * lo, hi=100 * hi, val_d=val, val_how=how,
                   invested=100 * np.mean([d[g].invested.mean() for g in G]),
                   invested_base=100 * np.mean([base[g].invested.mean() for g in G]),
                   turnover=100 * np.mean([d[g].turnover.mean() for g in G]), max_w=100 * max(d[g].max_w.max() for g in G))
        for g in G:
            rec[f'ce_g{g}'] = 5200 * s[g].mean()
            mg, log_, hig = C.block_bootstrap_diff(s[g].to_numpy(), b[g].to_numpy())
            rec[f'd_g{g}'] = 100 * mg
        yr = d[3].date.dt.year.to_numpy()
        for y in (2021, 2022, 2023):
            rec[f'd{y}'] = 5200 * (s.mean(axis=1) - b.mean(axis=1))[yr == y].mean()
        out.append(rec)
    T = pd.DataFrame(out)
    if not len(T):
        print('nothing finished yet')
        return
    T = T.sort_values('d', ascending=False)
    T.insert(0, 'rank', range(1, len(T) + 1))
    T.to_csv('data/processed/results/report_first_rankers_test.csv', index=False)
    with pd.option_context('display.width', 260, 'display.max_colwidth', 70, 'display.float_format', '{:+.1f}'.format):
        show = T.assign(diff=[f'{a:+.1f} [{b:+.1f}, {c:+.1f}]' for a, b, c in zip(T.d, T.lo, T.hi)])
        print(show[['rank', 'model', 'section', 'params', 'ce', 'diff', 'd_g3', 'd_g9', 'd_g18', 'd_g35', 'd2021', 'd2022',
                    'd2023', 'val_d', 'invested', 'turnover', 'max_w']].to_string(index=False))
        std = T[(T.kappa == 0) & T.section.eq('5')]
        if len(std) > 3:
            print('capacity ablation: rank correlation of validation (EXPERIMENTS.md) and test differences:',
                  round(std.val_d.corr(std.d, method='spearman'), 2), 'n =', len(std))


if __name__ == '__main__':
    main()
