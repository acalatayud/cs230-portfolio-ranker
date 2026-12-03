"""Own-holdings backtest of finished jobs on dev (2018) and val (2019-01..2020-06) of the real fold.

A job scores a ranker on the baseline's holdings (fast, what it was trained on). This is the number to
report: the ranker carries its own portfolio through common.backtest, the baseline QP is re-solved every week
from the ranker's holdings, costs are paid on the ranker's own trades. Run it only for a shortlist chosen on wf.

    python src/experiments/backtest.py JOB_ID [JOB_ID ...] [--procs 14]
Per job: every seed and the ensemble (the seeds' portfolios averaged each week), 4 investors, 2 splits.
Outputs in data/processed/results/experiments/closed_loop/: <job_id>.parquet (weekly rows), base.parquet (the
baseline's own backtest, computed once), and summary.csv: CE minus baseline in pp/yr with a 95% paired block
bootstrap, by job, variant (seed_mean | ensemble), weeks (dev | val | pooled) and investor.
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
PC = 5200.0
REAL_FOLD = 'realX' if FD.EXT_WORLD else 'real'      # extended world: the real fold trained from 2001; same dev, val, baseline


def closed_loop(job):
    """One backtest in a worker process: jid None = the baseline; seeds = the models whose portfolios are averaged."""
    import torch
    import baselines as B
    from plugin import forecasts
    jid, split, gamma, seeds, label = job
    torch.set_num_threads(1)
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
        import core as K
        K.load_families()
        cfg = json.load(open(f'{JOBS}/{jid}.json'))['config']
        sp = K.FoldData(REAL_FOLD, 'cpu', needs=cfg.get('needs', ()), mclip=cfg.get('mclip', 3.0)).splits[split]
        assert (sp.weeks == weeks).all()
        models = []
        for s in seeds:
            m = K.make_model(cfg)
            m.load_state_dict(torch.load(f'{MODELS}/{jid}_s{s}.pt', map_location='cpu', weights_only=False)['state'])
            models.append(m.eval())
        gi = C.GAMMAS.index(gamma)
        t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)[None]

        @torch.no_grad()
        def pol(w, h, g, c):
            inp, _ = sp.batch(torch.tensor([gi]), torch.tensor([row[w]]))
            inp['x'], inp['h'] = t(base(w, h)), t(h)
            return torch.stack([m(inp)[0] for m in models]).mean(0).numpy()
        df = C.backtest(P, weeks, pol, gamma, name=label)
    df['split'], df['variant'] = split, label
    return df


def run(jids, procs=14, ensemble_only=False, seeds=None):
    os.makedirs(OUT, exist_ok=True)
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    jobs = []
    if not os.path.exists(f'{OUT}/base.parquet'):
        jobs += [(None, s, g, None, 'base') for s in ('dev', 'val') for g in C.GAMMAS]
    todo = [j for j in jids if not os.path.exists(f'{OUT}/{j}.parquet')]
    for jid in todo:
        js = seeds or json.load(open(f'{JOBS}/{jid}.json'))['seeds']
        for s in ('dev', 'val'):
            for g in C.GAMMAS:
                if not ensemble_only or len(js) == 1:
                    jobs += [(jid, s, g, [seed], f'seed{seed}') for seed in js]
                if len(js) > 1:
                    jobs.append((jid, s, g, js, 'ensemble'))
    if jobs:
        with get_context('spawn').Pool(min(len(jobs), procs)) as p:
            out = p.map(closed_loop, jobs, chunksize=1)
        for jid in [None] + todo:
            df = pd.concat([d for j, d in zip(jobs, out) if j[0] == jid] or [pd.DataFrame()], ignore_index=True)
            if len(df):
                df.to_parquet(f'{OUT}/{"base" if jid is None else jid}.parquet', index=False)
    return summary(jids)


def summary(jids=None):
    """summary.csv over every backtested job (or the given ones)."""
    base = pd.read_parquet(f'{OUT}/base.parquet')
    files = [f[:-8] for f in sorted(os.listdir(OUT)) if f.endswith('.parquet') and f != 'base.parquet' and '__wf' not in f and not f.startswith('unseen_')]
    rows = []
    for jid in files:
        res = json.load(open(f'{JOBS}/{jid}.json'))
        kappa = res['config'].get('kappa', 0.0)
        cl = pd.read_parquet(f'{OUT}/{jid}.parquet')
        score = lambda d: (d.U - kappa * d.dloss).to_numpy()
        seeds = cl[cl.variant.str.startswith('seed')]
        variants = {'seed_mean': seeds.groupby(['split', 'gamma', 'week'], as_index=False)[
            ['U', 'dloss', 'invested', 'turnover', 'max_w']].mean()}
        if (cl.variant == 'ensemble').any():
            variants['ensemble'] = cl[cl.variant == 'ensemble']
        for name, d in variants.items():
            m = d.merge(base[['split', 'gamma', 'week', 'U', 'dloss', 'invested', 'turnover']],
                        on=['split', 'gamma', 'week'], suffixes=('', '_b')).sort_values(['gamma', 'week'])
            m['d'] = (m.U - kappa * m.dloss) - (m.U_b - kappa * m.dloss_b)
            for weeks, ms in [('dev', m[m.split == 'dev']), ('val', m[m.split == 'val']), ('pooled', m)]:
                for g, dg in list(ms.groupby('gamma')) + [('mean', ms.groupby('week', as_index=False).mean(numeric_only=True))]:
                    dg = dg.sort_values('week')
                    mean, lo, hi = C.block_bootstrap_diff(dg.d.to_numpy(), np.zeros(len(dg)))
                    rows.append(dict(job_id=jid, family=res['family'], name=res['name'], kappa=kappa, variant=name,
                                     weeks=weeks, gamma=g, n=len(dg), dCE=100 * mean, lo=100 * lo, hi=100 * hi,
                                     invested=dg.invested.mean(), invested_base=dg.invested_b.mean(),
                                     turnover=dg.turnover.mean(), turnover_base=dg.turnover_b.mean()))
    tab = pd.DataFrame(rows)
    tab.to_csv(f'{OUT}/summary.csv', index=False)
    return tab if jids is None else tab[tab.job_id.isin(jids)]


def _weekly(jid):
    """Weekly score of a backtested job (the ensemble if it has one, else the mean of its seeds), or of 'base'."""
    cl = pd.read_parquet(f'{OUT}/{jid}.parquet')
    kappa = 0.0 if jid == 'base' else json.load(open(f'{JOBS}/{jid}.json'))['config'].get('kappa', 0.0)
    if jid != 'base':
        cl = cl[cl.variant == 'ensemble'] if (cl.variant == 'ensemble').any() else cl[cl.variant.str.startswith('seed')]
    return cl.groupby(['split', 'gamma', 'week'], as_index=False)[['U', 'dloss']].mean(), kappa


def versus(jid_a, jid_b):
    """Own-holdings CE of job a minus job b (or 'base'), pp/yr, with a paired block-bootstrap interval, by
    weeks (dev | val | pooled) and investor. Both are scored with job a's loss aversion."""
    (a, kappa), (b, _) = _weekly(jid_a), _weekly(jid_b)
    m = a.merge(b, on=['split', 'gamma', 'week'], suffixes=('', '_b')).sort_values(['gamma', 'week'])
    m['d'] = (m.U - kappa * m.dloss) - (m.U_b - kappa * m.dloss_b)
    rows = []
    for weeks, ms in [('dev', m[m.split == 'dev']), ('val', m[m.split == 'val']), ('pooled', m)]:
        for g, dg in list(ms.groupby('gamma')) + [('mean', ms.groupby('week', as_index=False).mean(numeric_only=True))]:
            mean, lo, hi = C.block_bootstrap_diff(dg.sort_values('week').d.to_numpy(), np.zeros(len(dg)))
            rows.append(dict(a=jid_a, b=jid_b, kappa=kappa, weeks=weeks, gamma=g, dCE=100 * mean, lo=100 * lo, hi=100 * hi))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('jobs', nargs='*')
    ap.add_argument('--procs', type=int, default=14)
    ap.add_argument('--versus', default='', help='compare the (already backtested) jobs with this job instead of running')
    ap.add_argument('--ensemble_only', action='store_true', help='multi-seed jobs: only the ensemble')
    ap.add_argument('--seeds', default='', help='backtest only these seeds, e.g. 0 (default: the job\'s)')
    a = ap.parse_args()
    if a.versus:
        tab = pd.concat([versus(j, a.versus) for j in a.jobs]).assign(name=lambda d: d.a, variant='vs ' + a.versus)
    else:
        tab = run(a.jobs, a.procs, a.ensemble_only, [int(x) for x in a.seeds.split(',')] if a.seeds else None)
    show = tab[tab.gamma.astype(str) != 'mean'].assign(
        cell=lambda d: d.dCE.round(1).astype(str) + ' [' + d.lo.round(1).astype(str) + ', ' + d.hi.round(1).astype(str) + ']')
    with pd.option_context('display.width', 250, 'display.max_rows', 500):
        print(show.pivot_table(index=['name', 'variant', 'weeks'], columns='gamma', values='cell', aggfunc='first').to_string())
