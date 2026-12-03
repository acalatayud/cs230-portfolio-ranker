"""One row per finished job: the selection score and the error-analysis columns. Writes results.csv.

All numbers are CE minus the main baseline in pp/yr, on the baseline's holdings, mean of the four investors.
    wf            selection score: the val year of folds f2014..f2017 plus 2018 (dev of the real fold); 256 weeks
                  that the ranker never fitted. wf_lo, wf_hi: 95% paired 4-week block bootstrap. wf_g*: by investor.
                  wf_y*: by year. yrs_pos: years (of 5) with a positive difference. wf_ens: the seeds' portfolios
                  averaged (same as wf for one seed).
    wf_own        the same weeks with the ranker carried on its own holdings (core.evaluate_own). It removes the weekly charge for the distance to the
                  baseline's holdings; the baseline portfolio it corrects is still the one on the baseline's path.
    train         fitted weeks, mean of the five folds          (low: the model does not even fit = bias)
    train_dev     held-out weeks from the fitted period         (train - train_dev = variance)
    wf            later years                                   (train_dev - wf = change of period)
    val           2019-01..2020-06 of the real fold: confirmation only, never used to choose anything
    d_ref         wf minus the wf of the reference job with the same loss aversion and number of seeds
                  (ref.linexpo: linear mix + goal exposure, the linear ranker of EXPERIMENTS.md), with interval
    python src/experiments/aggregate.py     writes data/processed/results/experiments/results.csv (the
    search columns) and results_full.csv (with the confirmation split; only for the final report)
"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import pandas as pd

import common as C
import folds as FD

JOBS = f'{FD.EXP_OUT}/jobs'
PC = 5200.0
YEARS = [('f2014', 'val', 2014), ('f2015', 'val', 2015), ('f2016', 'val', 2016), ('f2017', 'val', 2017),
         ('real', 'dev', 2018)]
if FD.EXT_WORLD:                                             # the extended-history world: val years 2005..2013
    YEARS = [(f, 'val', int(f[1:])) for f in FD.WF_FOLDS]
REF = 'linexpo'


def wf_series(A, ens=False, own=False):
    """Weekly U minus baseline on the selection weeks, (G, 256), in time order; None if a fold is missing.
    own: the ranker carried on its own holdings (core.evaluate_own) instead of the baseline's."""
    k = ('ownens' if ens else 'own') if own else ('dens' if ens else 'd')
    if any(f'{f}_{s}_{k}' not in A for f, s, _ in YEARS):
        return None
    return np.concatenate([A[f'{f}_{s}_{k}'] for f, s, _ in YEARS], 1)


def ci(d):
    """Mean and 95% block-bootstrap interval of a weekly series, in pp/yr."""
    m, lo, hi = C.block_bootstrap_diff(d, np.zeros_like(d))
    return 100 * m, 100 * lo, 100 * hi


def row_of(res, A):
    cfg = res['config']
    t = cfg.get('train') or {}
    r = dict(job_id=res['job_id'], family=res['family'], name=res['name'], tag=res['tag'], seeds=len(res['seeds']),
             kappa=cfg.get('kappa', 0.0), params=res.get('params'), minutes=round(res['minutes'], 2),
             scorer=(cfg.get('scorer') or {}).get('name', 'none'), exposure=(cfg.get('exposure') or {}).get('name', 'none'))
    d = wf_series(A)
    if d is not None:
        r['wf'], r['wf_lo'], r['wf_hi'] = ci(d.mean(0))
        for gi, g in enumerate(C.GAMMAS):
            r[f'wf_g{g}'] = PC * d[gi].mean()
        pos = 0
        for f, s, y in YEARS:
            r[f'wf_y{y}'] = PC * A[f'{f}_{s}_d'].mean()
            pos += r[f'wf_y{y}'] > 0
        r['yrs_pos'] = pos
        r['wf_ens'] = PC * wf_series(A, ens=True).mean()
    o = wf_series(A, own=True)
    if o is not None:
        r['wf_own'], r['wf_own_lo'], r['wf_own_hi'] = ci(o.mean(0))
        for gi, g in enumerate(C.GAMMAS):
            r[f'wf_own_g{g}'] = PC * o[gi].mean()
        r['wf_own_ens'] = PC * wf_series(A, ens=True, own=True).mean()
    F = res['folds']
    for s in ('train', 'train_dev'):
        v = [F[f][s]['dCE'] for f in F if s in F[f]]
        r[s] = float(np.mean(v)) if v else np.nan
    if d is not None:
        r['gap_var'], r['gap_shift'] = r['train'] - r['train_dev'], r['train_dev'] - r['wf']
    rk = 'real' if 'real' in F else 'realX' if 'realX' in F else None      # realX: the real fold trained from 2001
    if rk:
        F = dict(F, real=F[rk])
        A = dict(A, real_val_d=A[f'{rk}_val_d'])
        v = F['real']['val']
        r['val'], r['val_ens'], r['val_seed_sd'] = v['dCE'], v['dCE_ens'], v['seed_sd']
        _, r['val_lo'], r['val_hi'] = ci(A['real_val_d'].mean(0))
        for gi, g in enumerate(C.GAMMAS):
            r[f'val_g{g}'] = v['dCE_g'][gi]
        r['real_train'], r['real_train_dev'], r['real_dev'] = (F['real'][s]['dCE'] for s in ('train', 'train_dev', 'dev'))
        r['d_invested_val'], r['maxw_val'], r['turnover_val'] = v['d_invested'], v['maxw'], v['turnover']
        if 'mult_g' in v:
            r['mult_val'] = '/'.join(f'{m:.2f}' for m in v['mult_g'])
        if 'dCE_own' in v:
            r['val_own'], r['val_own_ens'] = v['dCE_own'], v['dCE_own_ens']
    r['kept_epoch'] = float(np.mean([x['best_epoch'] for x in res['train']]))
    r['epochs'], r['lr'], r['bs'], r['wd'], r['opt'] = (t.get(k) for k in ('epochs', 'lr', 'bs', 'wd', 'opt'))
    r['config'] = json.dumps(cfg, sort_keys=True)
    return r


def load(tag=None, family=None):
    rows, arrs = [], {}
    for p in sorted(glob.glob(f'{JOBS}/*.json')):
        try:
            res = json.load(open(p))
            if (tag and res.get('tag') != tag) or (family and res.get('family') != family):
                continue
            A = dict(np.load(p[:-5] + '.npz'))
        except (OSError, ValueError):
            continue
        rows.append(row_of(res, A))
        arrs[res['job_id']] = A
    return pd.DataFrame(rows), arrs


def add_ref(df, arrs, all_df=None, all_arrs=None):
    """d_ref: wf minus the reference ranker's wf (same kappa and number of seeds), with a paired interval."""
    all_df, all_arrs = (df, arrs) if all_df is None else (all_df, all_arrs)
    refs = all_df[(all_df.family == 'ref') & (all_df.name.str.startswith(REF))] if len(all_df) else all_df
    out = []
    for _, r in df.iterrows():
        m = refs[(refs.kappa == r.kappa) & (refs.seeds == r.seeds)] if len(refs) else refs
        d = wf_series(arrs[r.job_id])
        if len(m) and d is not None:
            dr = wf_series(all_arrs[m.iloc[0].job_id])
            out.append(ci(d.mean(0) - dr.mean(0)))
        else:
            out.append((np.nan, np.nan, np.nan))
    df['d_ref'], df['d_ref_lo'], df['d_ref_hi'] = zip(*out) if out else ([], [], [])
    out = []                                                  # the same on own holdings, where both jobs have it
    for _, r in df.iterrows():
        m = refs[(refs.kappa == r.kappa) & (refs.seeds == r.seeds)] if len(refs) else refs
        m = m[m.wf_own.notna()] if len(m) and 'wf_own' in m else m.iloc[:0]
        d = wf_series(arrs[r.job_id], own=True)
        out.append(ci(d.mean(0) - wf_series(all_arrs[m.iloc[0].job_id], own=True).mean(0))[0]
                   if len(m) and d is not None else np.nan)
    df['d_ref_own'] = out
    return df


def table():
    df, arrs = load()
    if len(df):
        df = add_ref(df, arrs).sort_values('wf', ascending=False)
        df.to_csv(f'{FD.EXP_OUT}/results_full.csv', index=False)       # with the confirmation split: for the report
        df[[c for c in df if 'val' not in c]].to_csv(f'{FD.EXP_OUT}/results.csv', index=False)   # for choosing configurations
    return df, arrs


def show(tag=None, family=None, top=40, sort='wf', kappa=None):
    """The selection score and the fit diagnostics, without the confirmation split."""
    all_df, all_arrs = load()
    if not len(all_df):
        print('no finished jobs')
        return
    df = all_df
    if tag:
        df = df[df.tag == tag]
    if family:
        df = df[df.family == family]
    if kappa is not None:
        df = df[df.kappa == kappa]
    if not len(df):
        print('no finished jobs for this filter')
        return
    df = add_ref(df.copy(), all_arrs, all_df, all_arrs)
    cols = ['name', 'seeds', 'kappa', 'params', 'wf', 'wf_lo', 'wf_hi', 'd_ref', 'yrs_pos'] + \
        [f'wf_g{g}' for g in C.GAMMAS] + ['wf_ens', 'train', 'train_dev', 'gap_var', 'gap_shift', 'kept_epoch', 'minutes']
    cols = [c for c in cols if c in df]
    sort = sort if sort in df else 'train_dev'                # jobs on a subset of folds have no wf
    with pd.option_context('display.width', 250, 'display.max_rows', 500, 'display.max_colwidth', 44):
        print(df.sort_values(sort, ascending=False).head(top)[cols].round(2).to_string(index=False))
    print(f'\n{len(df)} jobs. pp/yr vs the main baseline; wf = selection score (2014-2018 held-out years), '
          'd_ref = wf minus ref.linexpo. See aggregate.py for the columns.')


if __name__ == '__main__':
    df, _ = table()
    print(len(df), 'jobs ->', f'{FD.EXP_OUT}/results.csv')
