"""Investors the rankers never saw: gamma = 5 and 26 (between the training investors 3, 9, 18, 35).

The rankers are conditioned on the investor only through g, the standardized log gamma. This applies the
fitted real-fold rankers, unchanged, to two investors that were in no training batch, on dev (2018) and val
(2019-01..2020-06), against the main baseline built for those investors (the same QP with their gamma).
Nothing is fitted here except the standardization of the baseline-diagnostic inputs, which uses the unseen
investor's own baseline path on the fitted training weeks (as for the training investors).

    python src/experiments/unseen.py build                      baseline portfolios and inputs for gamma 5, 26
    python src/experiments/unseen.py eval JOB_ID [JOB_ID ...]   own-holdings backtest (baseline QP re-solved)
Outputs: data/processed/experiments/base_realU.npz, feat_realU.npz;
data/processed/results/experiments/closed_loop/unseen_<job_id>.parquet, unseen_base.parquet and
unseen_summary.csv (CE minus baseline in pp/yr with 95% paired block-bootstrap intervals; column base_holdings
is the same difference scored on the baseline's holdings).
Rankers whose exposure head indexes the investor (free multipliers or free slopes) cannot be applied.
"""
import argparse
import json
import os
import sys
from multiprocessing import get_context

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import pandas as pd

import common as C
import folds as FD

UNSEEN = [5, 26]
ORIG = list(C.GAMMAS)
FOLD = 'realU'
OUT = f'{FD.EXP_OUT}/closed_loop'
JOBS, MODELS = f'{FD.EXP_OUT}/jobs', f'{FD.EXP_DATA}/models'


def patch():
    """Turn this process into one whose investors are UNSEEN. The standardized log gamma stays on the training
    grid (ranker.gstd is replaced by a table computed from it), so g for gamma 5 and 26 is what the fitted
    networks expect."""
    import core as K                                         # imported first: INFO keeps the training grid
    import ranker as R
    grid = np.log(ORIG)
    table = {float(g): float((np.log(g) - grid.mean()) / grid.std()) for g in ORIG + UNSEEN}
    C.GAMMAS[:] = UNSEEN
    R.gstd = lambda gamma: table[float(gamma)]
    return K


def build_base(job):
    split, gamma = job
    return FD.run_base(('real', split, gamma))


def build(procs=6):
    import features as FT
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    with get_context('spawn').Pool(procs) as p:
        out = p.map(build_base, [(s, g) for s in ('train', 'dev', 'val') for g in UNSEEN], chunksize=1)
    base = {}
    for split, g, rec in out:
        ws = sorted(rec)
        base[f'{split}_g{g}_weeks'] = np.array(ws)
        base[f'{split}_g{g}_h'] = np.stack([rec[w][0] for w in ws])
        base[f'{split}_g{g}_x'] = np.stack([rec[w][1] for w in ws])
    np.savez_compressed(FD.base_path(FOLD), **base)
    P = C.load_panel()
    weeks = FD.fold_weeks(P, 'real')
    sig = {s: FD.fold_forecasts('real', s)['sigma'] for s in weeks}
    Z = dict(np.load(f'{FD.EXP_DATA}/feat_real.npz'))
    C.GAMMAS[:] = UNSEEN                                      # the diagnostics loop over C.GAMMAS
    bg, bg2 = FT.base_diagnostics(P, 'real', base, weeks, sig), FT.base_diagnostics2(P, 'real', base, weeks, sig)
    C.GAMMAS[:] = ORIG
    for s in weeks:
        Z[f'{s}_bg'], Z[f'{s}_bg2'] = bg[s], bg2[s]
    np.savez_compressed(f'{FD.EXP_DATA}/feat_{FOLD}.npz', **Z)
    if not os.path.exists(f'{FD.EXP_DATA}/emb_{FOLD}.npz'):
        os.symlink('emb_real.npz', f'{FD.EXP_DATA}/emb_{FOLD}.npz')
    print('built', {k: v.shape for k, v in base.items() if k.endswith('_x')}, file=sys.stderr)


def closed_loop(job):
    """One own-holdings backtest for an unseen investor: jid None = that investor's baseline."""
    import torch
    import baselines as B
    from plugin import forecasts
    jid, split, gamma, seeds, label = job
    torch.set_num_threads(1)
    K = patch()
    K.load_families()
    P = C.load_panel()
    mu = B.train_moments(P)['mu_stock']
    qp = B.PluginQP(P.univ.shape[1], 252, gamma, C.COST)
    weeks = P.weeks(split)
    row = {w: k for k, w in enumerate(weeks)}
    sig = forecasts('gru_news', split)[1]

    def base(w, h):
        A, b = B.lw_factor(B.trailing(P, w), vol=sig[row[w]])
        return qp.solve(np.full(len(b), mu), A, b, h, P.fwd(w)[1].sum())

    if jid is None:
        df = C.backtest(P, weeks, lambda w, h, g, c: base(w, h), gamma, name='base')
    else:
        cfg = json.load(open(f'{JOBS}/{jid}.json'))['config']
        sp = K.FoldData(FOLD, 'cpu', needs=cfg.get('needs', ()), mclip=cfg.get('mclip', 3.0)).splits[split]
        models = []
        for s in seeds:
            m = K.make_model(cfg)
            m.load_state_dict(torch.load(f'{MODELS}/{jid}_s{s}.pt', map_location='cpu', weights_only=False)['state'])
            models.append(m.eval())
        gi = UNSEEN.index(gamma)
        t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)[None]

        @torch.no_grad()
        def pol(w, h, g, c):
            inp, _ = sp.batch(torch.tensor([gi]), torch.tensor([row[w]]))
            inp['x'], inp['h'] = t(base(w, h)), t(h)
            return torch.stack([m(inp)[0] for m in models]).mean(0).numpy()
        df = C.backtest(P, weeks, pol, gamma, name=label)
    df['split'], df['variant'] = split, label
    return df


def base_holdings(jid):
    """CE minus baseline on the baseline's holdings for the unseen investors: {(split, gamma): pp/yr}."""
    import torch
    K = patch()
    K.load_families()
    res = json.load(open(f'{JOBS}/{jid}.json'))
    cfg = res['config']
    fd = K.FoldData(FOLD, 'cpu', needs=cfg.get('needs', ()), mclip=cfg.get('mclip', 3.0))
    out = {}
    for split in ('dev', 'val'):
        ds = []
        for s in res['seeds']:
            m = K.make_model(cfg)
            m.load_state_dict(torch.load(f'{MODELS}/{jid}_s{s}.pt', map_location='cpu', weights_only=False)['state'])
            e, _ = K.evaluate(m.eval(), fd.splits[split], cfg.get('kappa', 0.0))
            ds.append(e['U_r'] - e['U_b'])
        d = np.mean(ds, 0)
        for gi, g in enumerate(UNSEEN):
            out[split, g] = d[gi]
    C.GAMMAS[:] = ORIG
    return out


def evaluate(jids, procs=10):
    os.makedirs(OUT, exist_ok=True)
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    jobs = []
    if not os.path.exists(f'{OUT}/unseen_base.parquet'):
        jobs += [(None, s, g, None, 'base') for s in ('dev', 'val') for g in UNSEEN]
    todo = [j for j in jids if not os.path.exists(f'{OUT}/unseen_{j}.parquet')]
    for jid in todo:
        seeds = json.load(open(f'{JOBS}/{jid}.json'))['seeds']
        jobs += [(jid, s, g, seeds, 'ensemble' if len(seeds) > 1 else 'seed0') for s in ('dev', 'val') for g in UNSEEN]
    if jobs:
        with get_context('spawn').Pool(min(len(jobs), procs)) as p:
            out = p.map(closed_loop, jobs, chunksize=1)
        for jid in [None] + todo:
            df = pd.concat([d for j, d in zip(jobs, out) if j[0] == jid] or [pd.DataFrame()], ignore_index=True)
            if len(df):
                df.to_parquet(f'{OUT}/unseen_{"base" if jid is None else jid}.parquet', index=False)
    base = pd.read_parquet(f'{OUT}/unseen_base.parquet')
    rows = []
    for f in sorted(os.listdir(OUT)):
        if not f.startswith('unseen_') or not f.endswith('.parquet') or f == 'unseen_base.parquet':
            continue
        jid = f[7:-8]
        res = json.load(open(f'{JOBS}/{jid}.json'))
        kappa = res['config'].get('kappa', 0.0)
        bh = base_holdings(jid)
        m = pd.read_parquet(f'{OUT}/{f}').merge(base[['split', 'gamma', 'week', 'U', 'dloss', 'invested']],
                                                on=['split', 'gamma', 'week'], suffixes=('', '_b'))
        m['d'] = (m.U - kappa * m.dloss) - (m.U_b - kappa * m.dloss_b)
        for weeks, ms in [('dev', m[m.split == 'dev']), ('val', m[m.split == 'val']), ('pooled', m)]:
            for g, dg in ms.groupby('gamma'):
                dg = dg.sort_values('week')
                mean, lo, hi = C.block_bootstrap_diff(dg.d.to_numpy(), np.zeros(len(dg)))
                bhd = np.concatenate([bh[s, g] for s in (('dev', 'val') if weeks == 'pooled' else (weeks,))])
                rows.append(dict(job_id=jid, family=res['family'], name=res['name'], kappa=kappa, weeks=weeks, gamma=g,
                                 n=len(dg), dCE=100 * mean, lo=100 * lo, hi=100 * hi, base_holdings=5200 * bhd.mean(),
                                 invested=dg.invested.mean(), invested_base=dg.invested_b.mean()))
    tab = pd.DataFrame(rows)
    tab.to_csv(f'{OUT}/unseen_summary.csv', index=False)
    return tab


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['build', 'eval'])
    ap.add_argument('jobs', nargs='*')
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    if a.mode == 'build':
        build(min(a.procs, 6))
    else:
        tab = evaluate(a.jobs, a.procs)
        show = tab.assign(cell=lambda d: d.dCE.round(1).astype(str) + ' [' + d.lo.round(1).astype(str) + ', ' +
                          d.hi.round(1).astype(str) + ']  (base holdings ' + d.base_holdings.round(1).astype(str) + ')')
        with pd.option_context('display.width', 250, 'display.max_colwidth', 60):
            print(show.pivot_table(index=['name', 'weeks'], columns='gamma', values='cell', aggfunc='first').to_string())
