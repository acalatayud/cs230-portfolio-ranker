"""The one-time test run (2021-01-08..2023-11-24, common.SPLITS['test']) of our rankers.

The list was fixed on 2026-11-29, before any test number was seen by us: on own holdings,
the main baseline, the linear ranker (ref.linexpo.f4ceb006 / ref.linexpo_la.40307b1a) and the pinned risk-miss
rule (robust.pivot_m13_miss26_s3.79545883 / robust.pivot_m13m26_la_s3.5dbe61aa), trained on the real split as it
is. Note: Divyansh's test run of his own methods on the same years (dv/experiments 6bcb77a, 2026-12-02) was read
before this run, so the period's outcome (stock strategies lost to cash) was known; nothing below was chosen or
changed after that, and every other ranker here is exploratory.

Nothing is refitted. The milestone forecasters (trained 2010-2017, early-stopped on 2018) and the rankers' real-fold
weights are applied as they are. Fold 'realT' = the real fold with its 'val' split replaced by every decision week
from 2020-06-19 to the end of the test split: 2020-06-19..2020-12-31 is a warm-up (not scored, in no split) so that
the baseline's path, the holdings and the 13/26-week risk-miss inputs exist when the test starts, as they would in
a deployed system. Only test weeks are scored.

    python src/experiments/testrun.py prepare          forecasts (frozen checkpoints), baseline paths, inputs
    python src/experiments/testrun.py run [--procs 14] every backtest (primary arms first)
    python src/experiments/testrun.py table            test_report.md, test_levels.csv, test_primary.csv
Outputs: data/processed/results/experiments/testrun/
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import pandas as pd

import common as C
import folds as FD
import compare_certified as D

FOLD = 'realT'
WARM = '2020-06-19'
TEST = tuple(C.SPLITS['test'])
OUT = f'{FD.EXP_OUT}/testrun'
PRIMARY = {'std': {'linear ranker': 'ref.linexpo.f4ceb006', 'pinned risk-miss rule': 'robust.pivot_m13_miss26_s3.79545883'},
           'la': {'linear ranker': 'ref.linexpo_la.40307b1a', 'pinned risk-miss rule': 'robust.pivot_m13m26_la_s3.5dbe61aa'}}

# --- make the dvcmp machinery run on the test fold (done at import, so spawned workers get it too)
_orig_fold_weeks = FD.fold_weeks


def _fold_weeks(P, fold):
    if fold not in (FOLD, FOLD + 'U'):
        return _orig_fold_weeks(P, fold)
    real = _orig_fold_weeks(P, 'real')
    days = P.days[P.dec_idx]
    val = np.where((days >= pd.Timestamp(WARM)) & (days <= pd.Timestamp(TEST[1])))[0]
    return dict(train=real['train'], dev=real['dev'], val=val)


FD.fold_weeks = _fold_weeks
D.PERIODS = {'test': (FOLD, 'val')}
D.OUT, D.UNITS = OUT, f'{OUT}/units'


def test_mask(P, weeks):
    return np.asarray(P.days[P.dec_idx[weeks]] >= pd.Timestamp(TEST[0]))


# ------------------------------------------------------------------------------------------- prepare

def forecasts():
    """Frozen milestone forecasters on realT's weeks; checked against the saved test forecasts."""
    import torch
    import forecaster as F
    P = C.load_panel()
    FD.patch_splits(P, FOLD)
    N = P.univ.shape[1]
    weeks = FD.fold_weeks(P, FOLD)['val']
    m = test_mask(P, weeks)
    os.makedirs(FD.FC_DIR, exist_ok=True)
    for s in FD.SEEDS:
        for alpha in (False, True):
            ck = torch.load(FD.ck_path('real', s, alpha), map_location='cuda')
            data = F.Data(P, 'cuda', news=True)
            data.mean, data.std = ck['mean'].cuda(), ck['std'].cuda()
            model = F.Encoder('gru', data.F).cuda()
            model.load_state_dict(ck['state'])
            t, i = data.points('val', [0])
            mu, sig, _, _ = F.predict(model, data, t, i)
            mu, sig = mu.reshape(-1, N), sig.reshape(-1, N)
            assert len(mu) == len(weeks)
            old = np.load(FD.fc_path('real', s, alpha))
            ref, new = (old['test_alpha'], mu[m]) if alpha else (old['test_sigma'], sig[m])
            err = float(np.abs(ref - new).max() / (np.abs(ref).max() + 1e-12))
            D.log(f'forecast s{s} {"alpha" if alpha else "risk"}: test weeks {m.sum()}, max rel. diff to saved {err:.2e}')
            assert ref.shape == new.shape and err < 1e-3, err
            save = {k: old[k] for k in old.files if k.startswith(('train_', 'dev_'))}
            if alpha:
                save['val_alpha'] = mu
            else:
                save['val_mu'], save['val_sigma'] = mu, sig
            np.savez_compressed(FD.fc_path(FOLD, s, alpha), **save)


def links(jobs):
    for s in FD.SEEDS:
        for alpha in (False, True):
            for f in (FOLD, FOLD + 'U'):
                src, dst = FD.ck_path('real', s, alpha), FD.ck_path(f, s, alpha)
                if not os.path.lexists(dst):
                    os.symlink(os.path.basename(src), dst)
    for j in jobs:
        for s in D.job_seeds(j):
            dst = f'{D.MODELS}/{j}_{FOLD}_s{s}.pt'
            if not os.path.lexists(dst):
                os.symlink(f'{j}_s{s}.pt', dst)


def base_path(gamma):
    import baselines as B
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[v] = '1'
    P = C.load_panel()
    weeks = FD.fold_weeks(P, FOLD)['val']
    mu = B.train_moments(P)['mu_stock']                       # the real training mean, as in the real fold
    sig = FD.fold_forecasts(FOLD, 'val')['sigma']
    qp = B.PluginQP(P.univ.shape[1], 252, gamma, C.COST)
    row, rec = {w: k for k, w in enumerate(weeks)}, {}

    def pol(w, h, g, c):
        A, b = B.lw_factor(B.trailing(P, w), vol=sig[row[w]])
        return qp.solve(np.full(len(b), mu), A, b, h, P.fwd(w)[1].sum())
    C.backtest(P, weeks, pol, gamma, record=rec)
    return gamma, rec


def prepare(procs):
    import features as FT
    import unseen as UN
    jobs, twins = all_jobs()
    if not os.path.exists(FD.fc_path(FOLD, 2, True)):
        forecasts()
    links(jobs + twins)
    with get_context('spawn').Pool(min(procs, 6)) as p:
        out = dict(p.map(base_path, [3, 9, 18, 35, 5, 26], chunksize=1))
    for name, src, gs in ((FOLD, FD.base_path('real'), [3, 9, 18, 35]), (FOLD + 'U', FD.base_path('realU'), [5, 26])):
        old = np.load(src)
        save = {k: old[k] for k in old.files if k.startswith(('train_', 'dev_'))}
        for g in gs:
            ws = sorted(out[g])
            save[f'val_g{g}_weeks'] = np.array(ws)
            save[f'val_g{g}_h'] = np.stack([out[g][w][0] for w in ws])
            save[f'val_g{g}_x'] = np.stack([out[g][w][1] for w in ws])
        np.savez_compressed(FD.base_path(name), **save)
    FT.build(FOLD)
    FD.embed(FOLD)
    # unseen investors: the same inputs with the baseline diagnostics of gamma 5 and 26 (as unseen.build)
    P = C.load_panel()
    weeks = FD.fold_weeks(P, FOLD)
    sig = {s: FD.fold_forecasts(FOLD, s)['sigma'] for s in weeks}
    base = dict(np.load(FD.base_path(FOLD + 'U')))
    Z = {k: v for k, v in np.load(f'{FD.EXP_DATA}/feat_{FOLD}.npz').items() if not k.endswith('_bg3')}
    orig = list(C.GAMMAS)
    C.GAMMAS[:] = UN.UNSEEN
    bg, bg2 = FT.base_diagnostics(P, FOLD, base, weeks, sig), FT.base_diagnostics2(P, FOLD, base, weeks, sig)
    C.GAMMAS[:] = orig
    for s in weeks:
        Z[f'{s}_bg'], Z[f'{s}_bg2'] = bg[s], bg2[s]
    np.savez_compressed(f'{FD.EXP_DATA}/feat_{FOLD}U.npz', **Z)
    if not os.path.lexists(f'{FD.EXP_DATA}/emb_{FOLD}U.npz'):
        os.symlink(f'emb_{FOLD}.npz', f'{FD.EXP_DATA}/emb_{FOLD}U.npz')
    D.log('prepare done')


# ------------------------------------------------------------------------------------------- run

def all_jobs():
    jobs, twins = D.joblist()
    tw = sorted(set(twins.values()) | set(PRIMARY['la'].values()))
    return jobs, tw


def units():
    jobs, twins = all_jobs()
    prim = list(PRIMARY['std'].values())
    prim_la = list(PRIMARY['la'].values())
    order = [(a, g) for a in ['base'] + prim for g in (3, 9, 18, 35)] + [(a, g) for a in prim_la for g in (3, 9, 18, 35)]
    order += [(a, g) for a in ['base'] + prim for g in (5, 26)]
    order += [(a, g) for a in ['textbook', 'dvlw'] + [j for j in jobs if j not in prim] for g in D.GAMMAS]
    order += [(t, 9) for t in twins if t not in prim_la]
    if os.path.exists(D.DV_SIGMA) and np.isfinite(np.load(D.DV_SIGMA)['sigma'][-30:]).any():
        order += [('dvopp', g) for g in D.GAMMAS]
    seen, out = set(), []
    for a, g in order:
        u = (a, 'test', g)
        if u in seen or os.path.exists(D.unit_path(*u)) or os.path.exists(D.unit_path(*u)[:-8] + '.na'):
            continue
        seen.add(u)
        out.append(u)
    return out


def tunit(u):
    return D.unit(u)


def run(procs):
    os.makedirs(D.UNITS, exist_ok=True)
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[v] = '1'
    us = units()
    D.log(f'test run: {len(us)} backtests, {procs} processes')
    with get_context('spawn').Pool(procs, maxtasksperchild=1) as p:
        for k, _ in enumerate(p.imap(tunit, us, chunksize=1)):
            if (k + 1) % 20 == 0:
                try:
                    table(quiet=True)
                except Exception as e:
                    D.log(f'table failed: {e!r}')
    table()


# ------------------------------------------------------------------------------------------- tables

def series(arm, g, kappa):
    p = D.unit_path(arm, 'test', g)
    if not os.path.exists(p):
        return None
    d = pd.read_parquet(p)
    d = d[d.date >= pd.Timestamp(TEST[0])].sort_values('week')
    return pd.Series((d.U - kappa * d.dloss).to_numpy(), index=d.week.to_numpy()), d


def table(quiet=False):
    jobs, twins_all = all_jobs()
    _, twins = D.joblist()
    res = {j: json.load(open(f'{D.JOBS}/{j}.json')) for j in jobs}
    label = lambda a: D.REF_LABEL.get(a) or f"{res[a]['family']}.{res[a]['name']}"
    # primary: mean over the four investors, standard and loss-averse
    rows = []
    for kind, kappa in (('standard', 0.0), ('loss-averse', D.KAPPA)):
        base = [series('base', g, kappa) for g in (3, 9, 18, 35)]
        if any(b is None for b in base):
            continue
        b = pd.concat([x[0] for x in base], axis=1).mean(1)
        rows.append(dict(investors=kind, strategy='main baseline', ce=5200 * b.mean(), n=len(b)))
        for name, jid in PRIMARY['std' if kappa == 0 else 'la'].items():
            ss = [series(jid, g, kappa) for g in (3, 9, 18, 35)]
            if any(s is None for s in ss):
                continue
            a = pd.concat([x[0] for x in ss], axis=1).mean(1)
            mean, lo, hi = C.block_bootstrap_diff(a.to_numpy(), b.loc[a.index].to_numpy())
            per = {}
            for g, s, bb in zip((3, 9, 18, 35), ss, base):
                m_, l_, h_ = C.block_bootstrap_diff(s[0].to_numpy(), bb[0].loc[s[0].index].to_numpy())
                per[f'g{g}'] = f'{100 * m_:+.1f} [{100 * l_:+.1f}, {100 * h_:+.1f}]'
            yrs = {}
            for y in (2021, 2022, 2023):
                k = pd.Index(P_YEARS.get(y, []))
                k = a.index.intersection(k)
                yrs[str(y)] = 5200 * (a.loc[k] - b.loc[k]).mean() if len(k) else np.nan
            rows.append(dict(investors=kind, strategy=name, job=jid, ce=5200 * a.mean(), d=100 * mean, lo=100 * lo,
                             hi=100 * hi, **per, **{f'd{y}': v for y, v in yrs.items()}, n=len(a)))
    prim = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    prim.to_csv(f'{OUT}/test_primary.csv', index=False)
    # every arm, seven investors
    lev = []
    for arm in D.REFS + jobs:
        if arm == 'dvopp' and not os.path.exists(D.unit_path('dvopp', 'test', 3)):
            continue
        rec = dict(arm=arm, label=label(arm), kind='reference' if arm in D.REFS else 'ranker')
        for key, g, kappa in D.INVESTORS:
            src = twins.get(arm, arm) if kappa > 0 and arm not in D.REFS else arm
            s = series(src, g, kappa)
            if s is None:
                rec[key] = 'n/a' if os.path.exists(D.unit_path(src, 'test', g)[:-8] + '.na') else None
                continue
            rec[key] = 5200 * s[0].mean()
            rec[f'{key}_inv'] = s[1].invested.mean()
        vals = [rec[k] for k, _, _ in D.INVESTORS if isinstance(rec.get(k), float)]
        rec['avg7'] = np.mean(vals) if len(vals) == len(D.INVESTORS) else None
        lev.append(rec)
    L = pd.DataFrame(lev)
    L.to_csv(f'{OUT}/test_levels.csv', index=False)
    report(prim, L)
    if not quiet:
        with pd.option_context('display.width', 250, 'display.max_colwidth', 45, 'display.float_format', '{:+.1f}'.format):
            print(prim.to_string(index=False))
            print(L[['label'] + [k for k, _, _ in D.INVESTORS] + ['avg7']].to_string(index=False))
    return prim, L


def _years():
    P = C.load_panel()
    days = P.days[P.dec_idx]
    return {y: list(np.where(days.year == y)[0]) for y in (2021, 2022, 2023)}


P_YEARS = {}


def report(prim, L):
    f = lambda v: v if isinstance(v, str) else ('' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:+.1f}')
    lines = [f'# Test run, 2021-01-08..2023-11-24 ({time.strftime("%Y-%m-%d %H:%M")} UTC)', '',
             'The list was fixed in advance (2026-11-29). CE in % per year on own holdings; differences against the main',
             'baseline with 95% paired 4-week block-bootstrap intervals. Mean over gamma = 3, 9, 18, 35.', '',
             '## Primary', '', '| Investors | Strategy | CE | minus baseline | 2021 | 2022 | 2023 | g3 | g9 | g18 | g35 |',
             '|---|---|---|---|---|---|---|---|---|---|---|']
    for _, r in prim.iterrows():
        d = '' if pd.isna(r.get('d')) else f"{r.d:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}]"
        lines.append(f"| {r.investors} | {r.strategy} | {f(r.ce)} | {d} | {f(r.get('d2021'))} | {f(r.get('d2022'))} | "
                     f"{f(r.get('d2023'))} | {r.get('g3', '') if isinstance(r.get('g3'), str) else ''} | "
                     f"{r.get('g9', '') if isinstance(r.get('g9'), str) else ''} | {r.get('g18', '') if isinstance(r.get('g18'), str) else ''} | "
                     f"{r.get('g35', '') if isinstance(r.get('g35'), str) else ''} |")
    keys = [k for k, _, _ in D.INVESTORS]
    lines += ['', '## Every strategy, seven investors (exploratory except the primary rows)', '',
              '| Strategy | ' + ' | '.join(keys) + ' | avg7 |', '|---|' + '---|' * (len(keys) + 1)]
    for _, r in L.iterrows():
        lines.append(f'| {r.label} | ' + ' | '.join(f(r.get(k)) for k in keys) + f' | {f(r.get("avg7"))} |')
    open(f'{OUT}/test_report.md', 'w').write('\n'.join(lines) + '\n')


def run_extra(jobs, procs):
    """Exploratory: more finished jobs on the test weeks (real-fold weights, as everything else here).
    'job' = all six gammas; 'job@3,18,35' = those gammas only. The four training investors run first."""
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[v] = '1'
    spec = [(j.split('@')[0], [int(x) for x in j.split('@')[1].split(',')] if '@' in j else D.GAMMAS) for j in jobs]
    links([j for j, _ in spec])
    us = [(j, 'test', g) for j, gs in spec for g in gs]
    us = [u for u in us if not os.path.exists(D.unit_path(*u)) and not os.path.exists(D.unit_path(*u)[:-8] + '.na')]
    us.sort(key=lambda u: u[2] in (5, 26))
    D.log(f'test run, extra: {len(us)} backtests, {procs} processes')
    with get_context('spawn').Pool(procs, maxtasksperchild=1) as p:
        list(p.imap(tunit, us, chunksize=1))
    D.log('test run, extra: finished')


ORIG = ['ranker_v0curves_sigma_gru_news', 'ranker_v1_sigma_gru_news', 'ranker_linear_sigma_gru_news',
        'ranker_expo_sigma_gru_news', 'ranker_linexpo_sigma_gru_news', 'ranker_expo_la_sigma_gru_news',
        'ranker_linexpo_la_sigma_gru_news'] + [f'ablation_last/{n}' for n in (
            'linear', 'mlp2', 'mlp4', 'mlp8', 'mlp16', 'mlp32', 'mlp64', 'res64x4', 'mlp64_wd0.01', 'mlp64_wd0.1',
            'mlp64_b0.3', 'mlp64_b3')]


def orig_path(name, gamma):
    return f"{D.UNITS}/orig.{name.replace('/', '.')}__test__g{gamma}.parquet"


def orig_seeds(name):
    import glob
    return sorted(int(f.rsplit('_s', 1)[1][:-3]) for f in glob.glob(f'data/processed/models/{name}_s*.pt'))


def orig_unit(job):
    """A ranker of EXPERIMENTS.md (its saved ranker.py checkpoints, seeds' portfolios averaged) on the warm-up and
    test weeks, on its own holdings: the policy of ranker.closed_loop, unchanged."""
    import torch
    import baselines as B
    import ranker as R
    name, gamma = job
    t0 = time.time()
    torch.set_num_threads(1)
    P = C.load_panel()
    weeks = FD.fold_weeks(P, FOLD)['val']
    mu = B.train_moments(P)['mu_stock']
    sig = FD.fold_forecasts(FOLD, 'val')['sigma']
    qp = B.PluginQP(P.univ.shape[1], 252, gamma, C.COST)
    row = {w: k for k, w in enumerate(weeks)}
    cks = [torch.load(f'data/processed/models/{name}_s{s}.pt', map_location='cpu', weights_only=False)
           for s in orig_seeds(name)]
    models = []
    for ck in cks:
        m = R.Ranker(**R.known_args(ck['arch']))
        m.load_state_dict(ck['state'])
        models.append(m.eval())
    t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)[None]

    @torch.no_grad()
    def pol(w, h, g, c):
        A, b = B.lw_factor(B.trailing(P, w), vol=sig[row[w]])
        x = qp.solve(np.full(len(b), mu), A, b, h, P.fwd(w)[1].sum())
        z, mf = t(R.stock_features(P, w)), R.market_features(P, w)
        ws = [m(z, t((mf - ck['mstats'][0]) / ck['mstats'][1]), t(x), t(h), t(R.gstd(gamma)))[0]
              for m, ck in zip(models, cks)]
        return torch.stack(ws).mean(0).numpy()
    df = C.backtest(P, weeks, pol, gamma, name=name, cap=C.MAX_W if cks[0]['arch']['cap'] == 'hard' else None)
    df['period'], df['arm'], df['kappa'] = 'test', name, float(cks[0].get('kappa', 0.0))
    df['params'] = sum(p.numel() for p in models[0].parameters())
    df['seeds'] = len(models)
    df.to_parquet(orig_path(name, gamma), index=False)
    D.log(f'done orig {name} test g{gamma} ({len(df)} weeks, {time.time() - t0:.0f}s)')
    return job


def run_orig(procs):
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[v] = '1'
    us = [(n, g) for g in (35, 18, 9, 3) for n in ORIG if not os.path.exists(orig_path(n, g))]
    D.log(f'test run, EXPERIMENTS.md rankers: {len(us)} backtests, {procs} processes')
    with get_context('spawn').Pool(procs, maxtasksperchild=1) as p:
        list(p.imap(orig_unit, us, chunksize=1))
    D.log('test run, EXPERIMENTS.md rankers: finished')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['prepare', 'run', 'run-extra', 'run-orig', 'table'])
    ap.add_argument('jobs', nargs='*')
    ap.add_argument('--procs', type=int, default=14)
    a = ap.parse_args()
    os.makedirs(D.UNITS, exist_ok=True)
    if a.mode not in ('prepare', 'run-extra', 'run-orig'):
        P_YEARS.update(_years())
    {'prepare': lambda: prepare(a.procs), 'run': lambda: run(a.procs), 'run-extra': lambda: run_extra(a.jobs, a.procs),
     'run-orig': lambda: run_orig(a.procs), 'table': table}[a.mode]()
