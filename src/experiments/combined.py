"""The selection score over fourteen held-out years: 2005-2013 (extended-history folds) plus 2014-2018.

A configuration run in both worlds has the same job id in both (the id is a hash of the configuration and seeds),
so the two sets of weekly differences can be joined:
    main world   data/processed/results/experiments/jobs        val of f2014..f2017 and dev of real (2018)
    ext world    data/processed/ext/data/processed/results/experiments/jobs    val of x2005..x2013
wf14 is the CE minus baseline in pp/yr over all 14 years (716 weeks), mean of the four investors, on the
baseline's holdings, with a 95% paired block-bootstrap interval; wf_ext and wf_main are its two parts; own14 is
the same with the ranker carried on its own holdings (where both runs have it). The baseline of the earlier
folds is the same recipe refitted on earlier dates; there is no news before 2009, and its mean-return input is
the mean of 2001 to two years before each held-out year, which is low, so it holds much less stock there.

    python src/experiments/combined.py [--family F] [--kappa K] [--top N] [--sort wf14]
writes data/processed/results/experiments/results_combined.csv (run from the project root).
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import pandas as pd

import common as C

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
MAIN = f'{ROOT}/data/processed/results/experiments/jobs'
EXT = f'{ROOT}/data/processed/ext/data/processed/results/experiments/jobs'
EXT_KEYS = [(f'x{y}_val', y) for y in range(2005, 2014)]
MAIN_KEYS = [(f'f{y}_val', y) for y in range(2014, 2018)] + [('real_dev', 2018)]
PC = 5200.0


def series(A, keys, kind='d'):
    if any(f'{k}_{kind}' not in A for k, _ in keys):
        return None
    return np.concatenate([A[f'{k}_{kind}'] for k, _ in keys], 1)


def ci(d):
    m, lo, hi = C.block_bootstrap_diff(d, np.zeros_like(d))
    return 100 * m, 100 * lo, 100 * hi


def table():
    rows, arrs = [], {}
    for p in sorted(glob.glob(f'{EXT}/*.json')):
        jid = os.path.basename(p)[:-5]
        if not os.path.exists(f'{MAIN}/{jid}.json'):
            continue
        res = json.load(open(p))
        Ae, Am = dict(np.load(f'{EXT}/{jid}.npz')), dict(np.load(f'{MAIN}/{jid}.npz'))
        de, dm = series(Ae, EXT_KEYS), series(Am, MAIN_KEYS)
        if de is None or dm is None:
            continue
        d = np.concatenate([de, dm], 1)
        arrs[jid] = d
        cfg = res['config']
        r = dict(job_id=jid, family=res['family'], name=res['name'], seeds=len(res['seeds']), kappa=cfg.get('kappa', 0.0),
                 params=res.get('params'))
        r['wf14'], r['wf14_lo'], r['wf14_hi'] = ci(d.mean(0))
        r['wf_ext'], r['wf_main'] = PC * de.mean(), PC * dm.mean()
        for gi, g in enumerate(C.GAMMAS):
            r[f'wf14_g{g}'] = PC * d[gi].mean()
        pos = 0
        for A, keys in ((Ae, EXT_KEYS), (Am, MAIN_KEYS)):
            for k, y in keys:
                r[f'y{y}'] = PC * A[f'{k}_d'].mean()
                pos += r[f'y{y}'] > 0
        r['yrs_pos'] = pos
        oe, om = series(Ae, EXT_KEYS, 'own'), series(Am, MAIN_KEYS, 'own')
        r['own_ext'] = PC * oe.mean() if oe is not None else np.nan
        if oe is not None and om is not None:
            o = np.concatenate([oe, om], 1)
            r['own14'], r['own14_lo'], r['own14_hi'] = ci(o.mean(0))
            for gi, g in enumerate(C.GAMMAS):
                r[f'own14_g{g}'] = PC * o[gi].mean()
        r['config'] = json.dumps(cfg, sort_keys=True)
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values('wf14', ascending=False)
        df.to_csv(f'{ROOT}/data/processed/results/experiments/results_combined.csv', index=False)
    return df, arrs


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', default=None)
    ap.add_argument('--kappa', type=float, default=None)
    ap.add_argument('--top', type=int, default=50)
    ap.add_argument('--sort', default='wf14')
    a = ap.parse_args()
    df, _ = table()
    if a.family:
        df = df[df.family == a.family]
    if a.kappa is not None:
        df = df[df.kappa == a.kappa]
    cols = ['family', 'name', 'seeds', 'kappa', 'params', 'wf14', 'wf14_lo', 'wf14_hi', 'wf_ext', 'wf_main', 'yrs_pos'] + \
        [f'wf14_g{g}' for g in C.GAMMAS] + ['own14', 'own_ext', 'y2008', 'y2011', 'y2018']
    cols = [c for c in cols if c in df]
    with pd.option_context('display.width', 250, 'display.max_rows', 500):
        print(df.sort_values(a.sort, ascending=False).head(a.top)[cols].round(2).to_string(index=False))
    print(f'\n{len(df)} configurations run on both sets of folds. pp/yr vs the main baseline; wf14 = 2005-2018 (716 weeks).')
