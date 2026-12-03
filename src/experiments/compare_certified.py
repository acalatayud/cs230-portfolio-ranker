"""CE levels on Divyansh's development weeks (2015-01..2020-06) for his seven investors: our rankers and four
Markowitz references, to read next to cs230-dv/final_report.md (branch dv/experiments).

Weeks: val of f2015, f2016, f2017 (walk-forward folds: risk model refitted on the fold's past) + dev (2018) and val
(2019-01..2020-06) of the real fold: 281 weeks (his 286: our segments drop their last week).
Investors: gamma 3, 9, 18, 35; unseen 5, 26 (in no ranker's training); loss-averse gamma 9 (kappa 0.1).
Arms, each carried on its own holdings through common.backtest (10 bp, 10% cap):
  base      our main baseline plugin_gru_news_risk (fold-refitted GRU+news risk, fold's training mean return)
  textbook  textbook Markowitz: each stock's own 252-day mean return, Ledoit-Wolf covariance (baselines.markowitz_policy)
  dvopp     his strongest baseline "Markowitz + deep risk": the same QP with his deep volatility forecasts (prices +
            FinBERT news + earnings, refit every January, 3 seeds; regenerated here with his code) and his expected
            return (mean weekly stock return of all earlier years, the same for every stock)
  dvlw      his "Markowitz, Ledoit-Wolf": his expected return, plain Ledoit-Wolf covariance (no risk forecast)
  <job_id>  a ranker on top of the main baseline (the baseline QP re-solved every week from the ranker's holdings);
            multi-seed jobs: the seeds' portfolios averaged each week (the 'ensemble' variant)
Loss-averse gamma 9: the ranker's loss-averse twin (trained with kappa 0.1) on gamma 9 if there is one, else the
ranker itself; references: their gamma 9 path. Scored U - 0.1 x the week's daily losses.
Every arm uses our scoring convention (5-day holding, cash of the following week), so the levels are comparable
with each other; his code holds until the next decision and uses the cash rate known at the decision.

    python src/experiments/compare_certified.py build-unseen [--procs 8]   gamma 5, 26 baselines and inputs on f2015..f2017
    python src/experiments/compare_certified.py fit [--part i/n]           refit rankers on f2015..f2017 (GPU)
    python src/experiments/compare_certified.py run [--procs 16]           every missing (arm, period, investor) whose inputs exist
    python src/experiments/compare_certified.py table                      ce_levels.csv, ce_by_year.csv, report.md
    python src/experiments/compare_certified.py check                      reproduce two existing backtests exactly
Outputs: data/processed/results/experiments/dvcmp/ (units/ holds one parquet per backtest; progress.log).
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

OUT = f'{FD.EXP_OUT}/dvcmp'
UNITS = f'{OUT}/units'
CL = f'{FD.EXP_OUT}/closed_loop'
JOBS, MODELS = f'{FD.EXP_OUT}/jobs', f'{FD.EXP_DATA}/models'
JOBLIST = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'shown.json')
DV_SIGMA = 'data/processed/dv/forecasts/deep_price_news_earn.npz'
FOLDS = ['f2015', 'f2016', 'f2017']
PERIODS = {'2015': ('f2015', 'val'), '2016': ('f2016', 'val'), '2017': ('f2017', 'val'),
           '2018': ('real', 'dev'), '2019-20': ('real', 'val')}
STD, UNSEEN = [3, 9, 18, 35], [5, 26]
GAMMAS = STD + UNSEEN
KAPPA = 0.1
REFS = ['base', 'textbook', 'dvopp', 'dvlw']
REF_LABEL = {'base': 'Main baseline (Markowitz + GRU+news risk, equal returns)', 'textbook': 'Textbook Markowitz',
             'dvopp': 'Markowitz + deep risk (the certified pipeline\'s forecasts, this backtest)',
             'dvlw': 'Markowitz, Ledoit-Wolf (no risk forecast)'}
INVESTORS = [('g3', 3, 0.0), ('g5', 5, 0.0), ('g9', 9, 0.0), ('g18', 18, 0.0), ('g26', 26, 0.0), ('g35', 35, 0.0),
             ('g9_la', 9, KAPPA)]


def joblist():
    d = json.load(open(JOBLIST))
    return d['jobs'], d['twins']


def job_seeds(jid):
    return json.load(open(f'{JOBS}/{jid}.json'))['seeds']


def unit_path(arm, period, gamma):
    return f'{UNITS}/{arm}__{period}__g{gamma}.parquet'


def log(msg):
    os.makedirs(OUT, exist_ok=True)
    with open(f'{OUT}/progress.log', 'a') as f:
        f.write(f'{time.strftime("%m-%d %H:%M:%S")} {msg}\n')


# ------------------------------------------------------------------------------------------- reuse of old runs

def _pick(cl, jid):
    if jid == 'base':
        return cl
    if (cl.variant == 'ensemble').any():
        return cl[cl.variant == 'ensemble']
    return cl[cl.variant == 'seed0'] if len(job_seeds(jid)) == 1 else None


def existing(arm, period, gamma):
    """Weekly rows of an earlier own-holdings backtest of the same arm, period and investor (standard investors
    only: the old unseen-investor runs are recomputed here), or None."""
    if gamma in UNSEEN or arm not in (['base'] + joblist()[0] + list(joblist()[1].values())):
        return None
    fold, split = PERIODS[period]
    path = f'{CL}/{arm}.parquet' if fold == 'real' else f'{CL}/{arm}__wf.parquet'
    if not os.path.exists(path):
        return None
    cl = pd.read_parquet(path)
    cl = cl[(cl.split == split) if fold == 'real' else (cl.fold == fold)]
    cl = _pick(cl[cl.gamma == gamma], arm)
    return cl if cl is not None and len(cl) else None


def rows(arm, period, gamma):
    p = unit_path(arm, period, gamma)
    if os.path.exists(p):
        return pd.read_parquet(p)
    return existing(arm, period, gamma)


# ------------------------------------------------------------------------------------------- one backtest

def dv_mu(P):
    """His no-skill expected return per week: the mean over the universe of each earlier week's stock return
    (holding until the next decision), over weeks whose holding period ended before the decision year began."""
    W, D = len(P.dec_idx), len(P.days)
    hold = np.array([min(P.dec_idx[w + 1] - P.dec_idx[w], C.H) if w + 1 < W else min(C.H, D - 1 - P.dec_idx[w])
                     for w in range(W)])
    stock = np.array([(np.prod(1 + P.ret[t + 1:t + 1 + n][:, P.univ[w]], 0) - 1).mean()
                      for w, (t, n) in enumerate(zip(P.dec_idx, hold))])
    year = np.asarray(P.days[P.dec_idx].year)
    out = np.zeros(W)
    for y in np.unique(year):
        first = P.dec_idx[np.where(year == y)[0][0]]
        past = np.array([v for v in range(W) if year[v] < y and P.dec_idx[v] + hold[v] <= first], dtype=int)
        if len(past) < 40:
            past = np.where(year == year[0])[0]
        out[year == y] = stock[past].mean()
    return out


def dv_sigma(P, w, S):
    t, idx = P.dec_idx[w], P.univ[w]
    trail = P.ret[t - 19:t + 1][:, idx].std(0) * np.sqrt(C.H)
    s = S[w, idx]
    return np.where(np.isfinite(s) & (s > 0), s, np.maximum(trail, 1e-3))


def setup(period):
    """Panel, weeks and the main baseline's ingredients for a period, exactly as backtest.py / backtest_wf.py."""
    import baselines as B
    from plugin import forecasts
    P = C.load_panel()
    fold, split = PERIODS[period]
    if fold == 'real':
        weeks = P.weeks(split)
        sig = forecasts('gru_news', split)[1]
    else:
        weeks = FD.fold_weeks(P, fold)['val']
        FD.patch_splits(P, fold)
        sig = FD.fold_forecasts(fold, 'val')['sigma']
    mu = B.train_moments(P)['mu_stock']
    return P, weeks, sig, mu


def unit(job):
    arm, period, gamma = job
    t0 = time.time()
    import torch
    import baselines as B
    torch.set_num_threads(1)
    unseen = gamma in UNSEEN
    if unseen and arm not in REFS:
        import unseen as UN
        K = UN.patch()                                       # C.GAMMAS := [5, 26]; g on the training grid
    P, weeks, sig, mu = setup(period)
    fold, split = PERIODS[period]
    row = {w: k for k, w in enumerate(weeks)}
    qp = B.PluginQP(P.univ.shape[1], 252, gamma, C.COST)
    rfw = lambda w: P.fwd(w)[1].sum()

    def base(w, h):
        A, b = B.lw_factor(B.trailing(P, w), vol=sig[row[w]])
        return qp.solve(np.full(len(b), mu), A, b, h, rfw(w))

    try:
        if arm == 'base':
            pol = lambda w, h, g, c: base(w, h)
        elif arm == 'textbook':
            pol = B.markowitz_policy(P)
        elif arm in ('dvopp', 'dvlw'):
            m = dv_mu(P)
            S = np.load(DV_SIGMA)['sigma'] if arm == 'dvopp' else None

            def pol(w, h, g, c):
                A, b = B.lw_factor(B.trailing(P, w), vol=dv_sigma(P, w, S) if S is not None else None)
                return qp.solve(np.full(len(b), m[w]), A, b, h, rfw(w))
        else:
            if not unseen:
                import core as K
            K.load_families()
            cfg = json.load(open(f'{JOBS}/{arm}.json'))['config']
            name = ('real' if fold == 'real' else fold) + ('U' if unseen else '')
            sp = K.FoldData(name, 'cpu', needs=cfg.get('needs', ()), mclip=cfg.get('mclip', 3.0)).splits[split]
            assert (sp.weeks == weeks).all(), (arm, period)
            models = []
            for s in job_seeds(arm):
                f = f'{MODELS}/{arm}_s{s}.pt' if fold == 'real' else f'{MODELS}/{arm}_{fold}_s{s}.pt'
                m = K.make_model(cfg)
                m.load_state_dict(torch.load(f, map_location='cpu', weights_only=False)['state'])
                models.append(m.eval())
            gi = C.GAMMAS.index(gamma)
            t = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32)[None]

            @torch.no_grad()
            def pol(w, h, g, c):
                inp, _ = sp.batch(torch.tensor([gi]), torch.tensor([row[w]]))
                inp['x'], inp['h'] = t(base(w, h)), t(h)
                if unseen:                                   # a model that indexes the investor cannot be applied
                    inp['gi'] = torch.tensor([99])
                return torch.stack([m(inp)[0] for m in models]).mean(0).numpy()
        df = C.backtest(P, weeks, pol, gamma, name=arm)
    except Exception as e:
        if not (unseen and isinstance(e, (IndexError, RuntimeError))):
            import traceback
            log(f'FAIL {arm} {period} g{gamma}: {repr(e)[:200]}')
            open(f'{OUT}/failures.log', 'a').write(f'--- {arm} {period} g{gamma}\n{traceback.format_exc()}\n')
            return job, None
        open(unit_path(arm, period, gamma)[:-8] + '.na', 'w').write(repr(e))
        log(f'NA   {arm} {period} g{gamma}: {repr(e)[:120]}')
        return job, None
    df['period'], df['arm'] = period, arm
    df.to_parquet(unit_path(arm, period, gamma), index=False)
    log(f'done {arm} {period} g{gamma} ({len(df)} weeks, {time.time() - t0:.0f}s)')
    return job, len(df)


# ------------------------------------------------------------------------------------------- what to run

def ready(arm, period, gamma):
    fold, _ = PERIODS[period]
    if arm == 'dvopp' and not os.path.exists(DV_SIGMA):
        return False
    if arm in REFS:
        return True
    if gamma in UNSEEN and not os.path.exists(f'{FD.EXP_DATA}/feat_{"real" if fold == "real" else fold}U.npz'):
        return False
    if fold != 'real':
        return all(os.path.exists(f'{MODELS}/{arm}_{fold}_s{s}.pt') for s in job_seeds(arm))
    return True


def todo():
    jobs, twins = joblist()
    units = [(a, p, g) for a in REFS + jobs for p in PERIODS for g in GAMMAS]
    units += [(t, p, 9) for t in twins.values() for p in PERIODS]
    out = []
    for u in units:
        if os.path.exists(unit_path(*u)) or os.path.exists(unit_path(*u)[:-8] + '.na') or existing(*u) is not None:
            continue
        out.append(u)
    return out


def run(procs):
    os.makedirs(UNITS, exist_ok=True)
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[v] = '1'
    left = todo()
    go = [u for u in left if ready(*u)]
    # longest first: real val (76 weeks) and sequence models (they rebuild their windows) before the rest
    go.sort(key=lambda u: (-(u[1] == '2019-20'), -(u[0].startswith('seq.')), u[0] in REFS))
    log(f'run: {len(go)} units ready of {len(left)} missing, {procs} processes')
    print(f'{len(go)} units ready of {len(left)} missing', file=sys.stderr)
    if go:
        with get_context('spawn').Pool(procs, maxtasksperchild=1) as p:
            for k, (u, n) in enumerate(p.imap_unordered(unit, go, chunksize=1)):
                if (k + 1) % 25 == 0:
                    try:
                        table(quiet=True)
                    except Exception as e:                   # the running summary must never stop the run
                        log(f'table failed: {e!r}')
    table()


# ------------------------------------------------------------------------------------------- inputs

def build_unseen(procs):
    """gamma 5 and 26 baselines (train/dev/val) and ranker inputs on f2015..f2017, as unseen.build does for real."""
    import features as FT
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
        os.environ[v] = '1'
    jobs = [(f, s, g) for f in FOLDS for s in ('train', 'dev', 'val') for g in UNSEEN]
    jobs.sort(key=lambda j: -(j[1] == 'train') * int(j[0][1:]))
    with get_context('spawn').Pool(procs) as p:
        out = p.map(FD.run_base, jobs, chunksize=1)
    P = C.load_panel()
    orig = list(C.GAMMAS)
    for fold in FOLDS:
        base = {}
        for (f, _, _), (split, g, rec) in zip(jobs, out):
            if f != fold:
                continue
            ws = sorted(rec)
            base[f'{split}_g{g}_weeks'] = np.array(ws)
            base[f'{split}_g{g}_h'] = np.stack([rec[w][0] for w in ws])
            base[f'{split}_g{g}_x'] = np.stack([rec[w][1] for w in ws])
        np.savez_compressed(FD.base_path(fold + 'U'), **base)
        weeks = FD.fold_weeks(P, fold)
        sig = {s: FD.fold_forecasts(fold, s)['sigma'] for s in weeks}
        Z = {k: v for k, v in np.load(f'{FD.EXP_DATA}/feat_{fold}.npz').items() if not k.endswith('_bg3')}
        C.GAMMAS[:] = UNSEEN
        bg, bg2 = FT.base_diagnostics(P, fold, base, weeks, sig), FT.base_diagnostics2(P, fold, base, weeks, sig)
        C.GAMMAS[:] = orig
        for s in weeks:
            Z[f'{s}_bg'], Z[f'{s}_bg2'] = bg[s], bg2[s]
        np.savez_compressed(f'{FD.EXP_DATA}/feat_{fold}U.npz', **Z)
        if not os.path.exists(f'{FD.EXP_DATA}/emb_{fold}U.npz'):
            os.symlink(f'emb_{fold}.npz', f'{FD.EXP_DATA}/emb_{fold}U.npz')
        log(f'build-unseen {fold}: ' + str({k: v.shape for k, v in base.items() if k.endswith('_x')}))
    links()


def links():
    """Sequence models read the fold's forecaster checkpoint by fold name; the unseen copies of a fold share it."""
    for fold in FOLDS + ['real']:
        for s in FD.SEEDS:
            for alpha in (False, True):
                src, dst = FD.ck_path(fold, s, alpha), FD.ck_path(fold + 'U', s, alpha)
                if os.path.exists(src) and not os.path.lexists(dst):
                    os.symlink(os.path.basename(src), dst)


def fit(part):
    """Refit every ranker and loss-averse twin on f2015..f2017 (the seeds of the job) where weights are missing."""
    import torch
    import core as K
    K.load_families()
    jobs, twins = joblist()
    allj = [j for j in jobs + list(twins.values())]
    i, n = (int(x) for x in part.split('/'))
    mine = [j for k, j in enumerate(allj) if k % n == i]
    for jid in mine:
        cfg = json.load(open(f'{JOBS}/{jid}.json'))['config']
        for fold in FOLDS:
            seeds = [s for s in job_seeds(jid) if not os.path.exists(f'{MODELS}/{jid}_{fold}_s{s}.pt')]
            if not seeds:
                continue
            t0 = time.time()
            fd = K.FoldData(fold, 'cuda', needs=cfg.get('needs', ()), mclip=cfg.get('mclip', 3.0))
            for seed in seeds:
                model, _, _ = K.train_one(cfg, fd, seed)
                torch.save(dict(state={k: v.cpu() for k, v in model.state_dict().items()}, config=cfg),
                           f'{MODELS}/{jid}_{fold}_s{seed}.pt')
            del fd
            torch.cuda.empty_cache()
            log(f'fit  {jid} {fold} seeds {seeds} ({time.time() - t0:.0f}s)')


# ------------------------------------------------------------------------------------------- tables

HIS_WEEKLY = 'data/processed/dv/experiments/v2_dev_500/weekly.csv.gz'
HIS_GOALS = {'gamma=3': 'g3', 'gamma=5 (unseen)': 'g5', 'gamma=9': 'g9', 'gamma=18': 'g18',
             'gamma=26 (unseen)': 'g26', 'gamma=35': 'g35', 'gamma=9, loss-averse': 'g9_la'}


def his_levels(yr):
    """His strategies from his own pipeline (run here on the regenerated forecasts, 500 stocks), restricted to
    our 281 weeks. His convention: hold until the next decision, cash rate known at the decision; his U already
    contains the loss-averse investor's kappa term."""
    if not os.path.exists(HIS_WEEKLY):
        return []
    base = weekly('base', 3)
    if base is None:
        return []
    period = dict(zip(base.week, base.period))
    H = pd.read_csv(HIS_WEEKLY)
    H = H[H.week.isin(period) & H.goal.isin(HIS_GOALS)]
    out = []
    for name, d in H.groupby('strategy', sort=False):
        rec = dict(arm=f'certified:{name}', label=f'Certified pipeline: {name}', kind='certified')
        for gname, key in HIS_GOALS.items():
            dg = d[d.goal == gname].sort_values('week')
            if not len(dg):
                continue
            s = dg.U.to_numpy()
            mean, lo, hi = C.block_bootstrap_diff(s, np.zeros(len(s)))
            rec[key], rec[f'{key}_lo'], rec[f'{key}_hi'], rec[f'{key}_n'] = 100 * mean, 100 * lo, 100 * hi, len(dg)
            if 'invested' in dg:
                rec[f'{key}_inv'] = dg.invested.mean()
            if 'turnover' in dg:
                rec[f'{key}_to'] = dg.turnover.mean()
            for p, dp in dg.assign(period=dg.week.map(period)).groupby('period'):
                yr.append(dict(arm=rec['arm'], investor=key, period=p, ce=5200 * dp.U.mean(), n=len(dp)))
        out.append(rec)
    return out

def weekly(arm, gamma):
    parts = [rows(arm, p, gamma) for p in PERIODS]
    if any(d is None for d in parts):
        return None
    out = []
    for p, d in zip(PERIODS, parts):
        out.append(d[['week', 'U', 'dloss', 'invested', 'turnover']].assign(period=p))
    return pd.concat(out, ignore_index=True).sort_values('week')


def table(quiet=False):
    jobs, twins = joblist()
    res = {j: json.load(open(f'{JOBS}/{j}.json')) for j in jobs}
    arms = REFS + jobs
    lev, yr = [], []
    for arm in arms:
        rec = dict(arm=arm, label=REF_LABEL[arm] if arm in REFS else f"{res[arm]['family']}.{res[arm]['name']}",
                   kind='reference' if arm in REFS else 'ranker')
        for key, g, kappa in INVESTORS:
            src = twins.get(arm, arm) if kappa > 0 and arm not in REFS else arm
            d = weekly(src, g)
            if d is None:
                na = any(os.path.exists(unit_path(src, p, g)[:-8] + '.na') for p in PERIODS)
                rec[key] = 'n/a' if na else None
                continue
            s = (d.U - kappa * d.dloss).to_numpy()
            mean, lo, hi = C.block_bootstrap_diff(s, np.zeros(len(s)))
            rec[key], rec[f'{key}_lo'], rec[f'{key}_hi'] = 100 * mean, 100 * lo, 100 * hi
            rec[f'{key}_inv'], rec[f'{key}_to'], rec[f'{key}_n'] = d.invested.mean(), d.turnover.mean(), len(d)
            if kappa > 0 and arm not in REFS:
                rec['la_source'] = 'twin' if src != arm else 'same model'
            for p, dp in d.assign(s=s).groupby('period'):
                yr.append(dict(arm=arm, investor=key, period=p, ce=5200 * dp.s.mean(), invested=dp.invested.mean(), n=len(dp)))
        lev.append(rec)
    lev += his_levels(yr)
    for rec in lev:
        vals = [rec[k] for k, _, _ in INVESTORS if isinstance(rec.get(k), float)]
        rec['avg7'] = np.mean(vals) if len(vals) == len(INVESTORS) else None
        rec['n_investors'] = len(vals)
    L = pd.DataFrame(lev)
    L.to_csv(f'{OUT}/ce_levels.csv', index=False)
    Y = pd.DataFrame(yr)
    Y.to_csv(f'{OUT}/ce_by_year.csv', index=False)
    write_report(L, Y)
    if not quiet:
        cols = ['label'] + [k for k, _, _ in INVESTORS] + ['avg7']
        with pd.option_context('display.width', 250, 'display.max_colwidth', 55, 'display.float_format', '{:+.1f}'.format):
            print(L[cols].to_string(index=False))
    return L


def fmt(v):
    return v if isinstance(v, str) else ('' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:+.1f}')


def write_report(L, Y):
    keys = [k for k, _, _ in INVESTORS]
    n_units = len([f for f in os.listdir(UNITS) if f.endswith('.parquet')]) if os.path.exists(UNITS) else 0
    left = len(todo())
    lines = [f'# CE levels on 2015-01..2020-06, seven investors ({time.strftime("%Y-%m-%d %H:%M")} UTC)', '',
             f'Backtests finished here: {n_units}; still missing: {left}. Blank = not run yet; n/a = the model indexes',
             'the investor, so it cannot be applied to an unseen one. CE in % per year, own holdings, 10 bp, 10% cap,',
             'average over 281 weeks (2015, 2016, 2017 from the walk-forward folds; 2018 and 2019-01..2020-06 from the real',
             'split). g9_la: gamma 9 with kappa 0.1, from the loss-averse twin where marked. avg7: mean of the seven.', '',
             '| Strategy | ' + ' | '.join(keys) + ' | avg7 | LA source |', '|---|' + '---|' * (len(keys) + 2)]
    for _, r in L.iterrows():
        lines.append(f'| {r.label} | ' + ' | '.join(fmt(r.get(k)) for k in keys) + f' | {fmt(r.get("avg7"))} | {r.get("la_source", "") if isinstance(r.get("la_source"), str) else ""} |')
    if len(Y):
        piv = Y[Y.arm.isin(REFS)].pivot_table(index=['arm', 'investor'], columns='period', values='ce')
        lines += ['', '## References by year (CE % per year)', '', '```', piv.round(1).to_string(), '```']
    open(f'{OUT}/report.md', 'w').write('\n'.join(lines) + '\n')


# ------------------------------------------------------------------------------------------- check

def check():
    """Recompute two existing backtests in a scratch name and compare with the saved weekly rows."""
    global UNITS
    UNITS = f'{OUT}/check'
    os.makedirs(UNITS, exist_ok=True)
    for arm, period, gamma in [('base', '2018', 9), ('ref.linexpo.f4ceb006', '2017', 18)]:
        ref = existing(arm, period, gamma)
        _, n = unit((arm, period, gamma))
        new = pd.read_parquet(unit_path(arm, period, gamma))
        print(arm, period, gamma, 'weeks', n, len(ref), 'max |dU| =', float(np.abs(new.U.to_numpy() - ref.U.to_numpy()).max()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['build-unseen', 'fit', 'run', 'table', 'check', 'links'])
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--part', default='0/1')
    a = ap.parse_args()
    os.makedirs(UNITS, exist_ok=True)
    {'build-unseen': lambda: build_unseen(a.procs), 'fit': lambda: fit(a.part), 'run': lambda: run(a.procs),
     'table': table, 'check': check, 'links': links}[a.mode]()
