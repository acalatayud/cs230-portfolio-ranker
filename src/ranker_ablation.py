"""Capacity and regularization ablation of the ranker on the main baseline.

Every variant is src/ranker.py with the flags below, 3 seeds, a fixed 30 epochs (no early stopping, so the curves
are comparable) and no backtest: the question is whether any capacity level learns a correction that carries over
to weeks it was not trained on.
    python src/ranker_ablation.py --run [--only mlp8,mlp16] [--jobs 3]     train the variants, then summarize
    python src/ranker_ablation.py                                           summarize the runs on disk
Outputs: data/processed/results/ranker_ablation.csv (CE minus baseline in pp/yr, mean of seeds, scored with the
baseline's holdings) and curves/ranker_ablation.png; each run's own files are under ablation/.
Columns: *_last = after the last epoch; *_at_td = at the epoch where the held-out training weeks (train-dev) were
best, chosen per seed, epoch 0 included (dev and val are untouched by that choice); *_at_dev = same with dev.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import curves as CV

OUT = 'data/processed/results'
COMMON = '--seeds 0,1,2 --sigma gru_news --epochs 30 --patience 30 --skip_backtest'
VARIANTS = {                      # name: (label, ranker.py flags); defaults are 2 hidden layers of 64, bound 1
    'linear':       ('Linear', '--arch linear'),
    'mlp2':         ('MLP, 2 layers of 2', '--width 2'),
    'mlp4':         ('MLP, 2 layers of 4', '--width 4'),
    'mlp8':         ('MLP, 2 layers of 8', '--width 8'),
    'mlp16':        ('MLP, 2 layers of 16', '--width 16'),
    'mlp32':        ('MLP, 2 layers of 32', '--width 32'),
    'mlp64':        ('MLP, 2 layers of 64 (ranker v1)', ''),
    'res64x4':      ('Residual MLP, 4 blocks of 64', '--arch resmlp --width 64 --depth 4'),
    'mlp64_wd0.01': ('2 layers of 64, weight decay 0.01', '--wd 0.01'),
    'mlp64_wd0.1':  ('2 layers of 64, weight decay 0.1', '--wd 0.1'),
    'mlp64_b0.3':   ('2 layers of 64, bound 0.3', '--bound 0.3'),
    'mlp64_b3':     ('2 layers of 64, bound 3', '--bound 3'),
}


def run(name):
    cmd = [sys.executable, 'src/ranker.py', *COMMON.split(), '--name', f'ablation/{name}', *VARIANTS[name][1].split()]
    with open(f'{OUT}/ablation/{name}.log', 'w') as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    print(name, 'done' if code == 0 else f'FAILED ({code})', file=sys.stderr)


def summarize(name):
    d = pd.read_csv(f'{OUT}/curves/ablation/{name}.csv')
    rows = []
    for _, p in d.pivot_table(index=['seed', 'epoch'], columns='split', values='dCE').groupby(level='seed'):
        p = p.droplevel('seed')
        last, e_td, e_dev = p.index.max(), p.train_dev.idxmax(), p.dev.idxmax()
        rows.append(dict(train_last=p.train[last], td_last=p.train_dev[last], dev_last=p.dev[last],
                         val_last=p.val[last], epoch_td=e_td, td_at_td=p.train_dev[e_td], dev_at_td=p.dev[e_td],
                         val_at_td=p.val[e_td], epoch_dev=e_dev, dev_at_dev=p.dev[e_dev], val_at_dev=p.val[e_dev]))
    return dict(variant=name, label=VARIANTS[name][0], params=int(d.params.iloc[0]), **pd.DataFrame(rows).mean()), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--only', default='')
    ap.add_argument('--jobs', type=int, default=3)
    a = ap.parse_args()
    names = [n for n in VARIANTS if not a.only or n in a.only.split(',')]
    if a.run:
        os.makedirs(f'{OUT}/ablation', exist_ok=True)
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(run, names))
    done = [n for n in VARIANTS if os.path.exists(f'{OUT}/curves/ablation/{n}.csv')]
    rows, frames = [], {}
    for n in done:
        r, d = summarize(n)
        rows.append(r)
        frames[f'{r["label"]}  ·  {r["params"]:,} parameters'] = d
    tab = pd.DataFrame(rows)
    tab.to_csv(f'{OUT}/ranker_ablation.csv', index=False)
    CV.ablation_figure(frames, f'{OUT}/curves/ranker_ablation.png', 'Ranker capacity and regularization: certainty-'
                       'equivalent return minus baseline, pp/yr, by epoch (mean of the four investors)')
    with pd.option_context('display.width', 250):
        print(tab.drop(columns='variant').round(2).to_string(index=False))


if __name__ == '__main__':
    main()
