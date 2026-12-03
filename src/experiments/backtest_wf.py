"""Own-holdings backtest of finished jobs on the val year of the walk-forward folds (2014, 2015, 2016, 2017).

backtest.py runs a ranker on its own holdings on 2018 and 2019-01..2020-06 (the real fold). This does the same
on the four earlier out-of-sample years, so that a shortlisted ranker has an own-holdings result on every year
it never fitted: 2014-2017 here, 2018 and 2019-2020H1 from backtest.py (331 weeks in all).
For each fold the job's configuration is refitted on the fold's training weeks (same seeds; a job keeps only
the real fold's weights), then carried through common.backtest on the fold's val year with the fold's own
baseline (risk forecasts and mean return from the fold's past only), exactly as folds.run_base built it.

    python src/experiments/backtest_wf.py JOB_ID [JOB_ID ...] [--procs 12] [--ensemble_only]
Outputs in data/processed/results/experiments/closed_loop/: <job_id>__wf.parquet, base__wf.parquet, and
summary_all.csv: CE minus baseline in pp/yr with a 95% paired block bootstrap by job, variant, investor and
period (each year 2014..2017, 2018, 2019-20, 'sel' = 2014-2018, 'all' = 2014-2020H1). Jobs must have been run
through backtest.py first for the 2018 and 2019-20 rows.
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

OUT = f'{FD.EXP_OUT}/closed_loop'
JOBS, MODELS = f'{FD.EXP_OUT}/jobs', f'{FD.EXP_DATA}/models'


def fit_folds(jid, device='cuda', seeds=None):
    """Refit the job's configuration on every walk-forward fold and save the weights."""
    import torch
    import core as K
    K.load_families()
    res = json.load(open(f'{JOBS}/{jid}.json'))
    cfg = res['config']
    seeds = seeds or res['seeds']
    for fold in FD.WF_FOLDS:
        if all(os.path.exists(f'{MODELS}/{jid}_{fold}_s{s}.pt') for s in seeds):
            continue
        fd = K.FoldData(fold, device, needs=cfg.get('needs', ()), mclip=cfg.get('mclip', 3.0))
        for seed in seeds:
            model, _, _ = K.train_one(cfg, fd, seed)
            torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, config=cfg),
                       f'{MODELS}/{jid}_{fold}_s{seed}.pt')
        del fd
        torch.cuda.empty_cache()
    return seeds


def closed_loop(job):
    """One backtest on a fold's val year: jid None = the fold's baseline."""
    import torch
    import baselines as B
    jid, fold, gamma, seeds, label = job
    torch.set_num_threads(1)
    P = C.load_panel()
    weeks = FD.fold_weeks(P, fold)['val']
    FD.patch_splits(P, fold)                                  # the fold's training weeks define the mean return
    mu = B.train_moments(P)['mu_stock']
    qp = B.PluginQP(P.univ.shape[1], 252, gamma, C.COST)
    row = {w: k for k, w in enumerate(weeks)}
    sig = FD.fold_forecasts(fold, 'val')['sigma']

    def base(w, h):
        A, b = B.lw_factor(B.trailing(P, w), vol=sig[row[w]])
        return qp.solve(np.full(len(b), mu), A, b, h, P.fwd(w)[1].sum())

    if jid is None:
        df = C.backtest(P, weeks, lambda w, h, g, c: base(w, h), gamma, name='base')
    else:
        import core as K
        K.load_families()
        cfg = json.load(open(f'{JOBS}/{jid}.json'))['config']
        sp = K.FoldData(fold, 'cpu', needs=cfg.get('needs', ()), mclip=cfg.get('mclip', 3.0)).splits['val']
        assert (sp.weeks == weeks).all()
        models = []
        for s in seeds:
            m = K.make_model(cfg)
            m.load_state_dict(torch.load(f'{MODELS}/{jid}_{fold}_s{s}.pt', map_location='cpu', weights_only=False)['state'])
            models.append(m.eval())
        gi = C.GAMMAS.index(gamma)
        t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)[None]

        @torch.no_grad()
        def pol(w, h, g, c):
            inp, _ = sp.batch(torch.tensor([gi]), torch.tensor([row[w]]))
            inp['x'], inp['h'] = t(base(w, h)), t(h)
            return torch.stack([m(inp)[0] for m in models]).mean(0).numpy()
        df = C.backtest(P, weeks, pol, gamma, name=label)
    df['fold'], df['variant'] = fold, label
    return df


def run(jids, procs=12, ensemble_only=False, seeds=None):
    os.makedirs(OUT, exist_ok=True)
    todo = [j for j in jids if not os.path.exists(f'{OUT}/{j}__wf.parquet')]
    seeds = {j: fit_folds(j, seeds=seeds) for j in todo}
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    jobs = []
    if not os.path.exists(f'{OUT}/base__wf.parquet'):
        jobs += [(None, f, g, None, 'base') for f in FD.WF_FOLDS for g in C.GAMMAS]
    for jid in todo:
        for f in FD.WF_FOLDS:
            for g in C.GAMMAS:
                if not ensemble_only or len(seeds[jid]) == 1:
                    jobs += [(jid, f, g, [s], f'seed{s}') for s in seeds[jid]]
                if len(seeds[jid]) > 1:
                    jobs.append((jid, f, g, seeds[jid], 'ensemble'))
    if jobs:
        with get_context('spawn').Pool(min(len(jobs), procs)) as p:
            out = p.map(closed_loop, jobs, chunksize=1)
        for jid in [None] + todo:
            df = pd.concat([d for j, d in zip(jobs, out) if j[0] == jid] or [pd.DataFrame()], ignore_index=True)
            if len(df):
                df.to_parquet(f'{OUT}/{"base" if jid is None else jid}__wf.parquet', index=False)
    return summary()


def weekly(jid, kappa):
    """Weekly score of a job (ensemble if it has one, else mean of seeds) or of 'base' on every out-of-sample
    year: (period, gamma, week, score)."""
    parts = []
    for path, period in ((f'{OUT}/{jid}__wf.parquet', None), (f'{OUT}/{jid}.parquet', 'real')):
        if not os.path.exists(path):                          # the extended world has no real-fold backtest
            continue
        cl = pd.read_parquet(path)
        if jid != 'base':
            cl = cl[cl.variant == 'ensemble'] if (cl.variant == 'ensemble').any() else cl[cl.variant.str.startswith('seed')]
        cl = cl.assign(period=cl.fold.str[1:] if period is None else cl.split.map({'dev': '2018', 'val': '2019-20'}))
        parts.append(cl.groupby(['period', 'gamma', 'week'], as_index=False)[['U', 'dloss', 'invested', 'turnover']].mean())
    d = pd.concat(parts, ignore_index=True)
    d['score'] = d.U - kappa * d.dloss
    return d


def compare(jid_a, jid_b='base'):
    """CE of job a minus job b (default: the baseline) on own holdings, pp/yr, with paired block-bootstrap
    intervals, by period and investor; both scored with job a's loss aversion."""
    res = json.load(open(f'{JOBS}/{jid_a}.json'))
    kappa = res['config'].get('kappa', 0.0)
    m = weekly(jid_a, kappa).merge(weekly(jid_b, kappa), on=['period', 'gamma', 'week'], suffixes=('', '_b'))
    m['d'] = m.score - m.score_b
    rows = []
    periods = [(p, m[m.period == p]) for p in sorted(m.period.unique())] + \
        [('sel', m[m.period != '2019-20']), ('all', m)]
    for name, mp in periods:
        for g, dg in list(mp.groupby('gamma')) + [('mean', mp.groupby('week', as_index=False).mean(numeric_only=True))]:
            dg = dg.sort_values('week')
            mean, lo, hi = C.block_bootstrap_diff(dg.d.to_numpy(), np.zeros(len(dg)))
            rows.append(dict(job_id=jid_a, versus=jid_b, family=res['family'], name=res['name'], kappa=kappa,
                             period=name, gamma=g, n=len(dg), dCE=100 * mean, lo=100 * lo, hi=100 * hi,
                             invested=dg.invested.mean(), invested_b=dg.invested_b.mean(),
                             turnover=dg.turnover.mean(), turnover_b=dg.turnover_b.mean()))
    return pd.DataFrame(rows)


def summary():
    jids = [f[:-12] for f in sorted(os.listdir(OUT)) if f.endswith('__wf.parquet') and f != 'base__wf.parquet'
            and (FD.EXT_WORLD or os.path.exists(f'{OUT}/{f[:-12]}.parquet'))]
    tab = pd.concat([compare(j) for j in jids], ignore_index=True) if jids else pd.DataFrame()
    tab.to_csv(f'{OUT}/summary_all.csv', index=False)
    return tab


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs', nargs='*')
    ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--versus', default='', help='compare the (already backtested) jobs with this job instead of running')
    ap.add_argument('--ensemble_only', action='store_true', help='multi-seed jobs: only the ensemble (4x fewer backtests)')
    ap.add_argument('--seeds', default='', help='refit and backtest only these seeds, e.g. 0 (default: the job\'s)')
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(',')] if a.seeds else None
    tab = pd.concat([compare(j, a.versus) for j in a.jobs]) if a.versus else run(a.jobs, a.procs, a.ensemble_only, seeds)
    tab = tab[tab.job_id.isin(a.jobs)] if a.jobs else tab
    show = tab.assign(cell=lambda d: d.dCE.round(1).astype(str) + ' [' + d.lo.round(1).astype(str) + ', ' + d.hi.round(1).astype(str) + ']')
    with pd.option_context('display.width', 250, 'display.max_rows', 500):
        print(show.assign(gamma=show.gamma.astype(str)).pivot_table(index=['name', 'period'], columns='gamma', values='cell', aggfunc='first').to_string())
