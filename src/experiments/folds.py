"""Walk-forward folds: the project's pipeline, shifted back in time.

A fold is (train, dev, val) by decision week. The last decision week of every segment is dropped, as in
common.SPLITS (its holding period would cross into the next segment):
    real    train 2010-2017   dev 2018   val 2019-01..2020-06     the project's own splits and milestone files
    f2017   train 2010-2015   dev 2016   val 2017
    f2016   train 2010-2014   dev 2015   val 2016
    f2015   train 2010-2013   dev 2014   val 2015
    f2014   train 2010-2012   dev 2013   val 2014
For a fold f20xx the main baseline is rebuilt with nothing from after the fold's dev year: the GRU + news risk
model (milestone settings) is refitted on the fold's train weeks with early stopping on the fold's dev year, the
plug-in QP uses the fold's training mean return, and the base portfolios x and holdings h are recorded on the
fold's train (in-sample forecasts, as in the project), dev and val weeks. A return (alpha) model is refitted the
same way; rankers may take it as an input. The recipe is the milestone's; only the dates move.

A ranker configuration is fitted once per fold on the fold's train weeks. Its selection score is the CE minus
the baseline on the val year of f2014..f2017 plus the dev year of `real` (2018): 256 weeks that neither the
ranker nor (for the val years) the risk model has seen. `real` val (2019-2020H1) is kept for confirmation.
The test split 2021-2023 is never read: inside a fold run common.SPLITS['test'] is the fold's val segment.
Run from data/processed/ext (see EXT_WORLD below) the same code builds nine earlier folds, x2005..x2013 (train
2001..val-2 | dev val-1 | val year), on the extended panel; there is no news before 2009, so the risk model of
those folds reads price inputs only.

    python src/experiments/folds.py all            everything below, in parallel (about 25 minutes)
    python src/experiments/folds.py forecast --fold f2014 --seed 0 --target vol|alpha
    python src/experiments/folds.py embed --fold f2014|real
    python src/experiments/folds.py base --fold f2014 [--check]     (--fold real --check: recompute and compare)
Outputs in data/processed/experiments/: forecasts/gru_news_<fold>[_alpha_mse]_s<seed>.npz, emb_<fold>.npz,
base_<fold>.npz (same keys as forecasts/plugin_sigma_gru_news_base.npz).
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
import pandas as pd

import common as C

EXP_DATA = 'data/processed/experiments'
EXP_OUT = 'data/processed/results/experiments'
FC_DIR = f'{EXP_DATA}/forecasts'
REAL = {k: tuple(v) for k, v in C.SPLITS.items()}          # the project's splits, before any fold patches them
FOLD_YEARS = {
    'f2014': dict(train=(2010, 2012), dev=(2013, 2013), val=(2014, 2014)),
    'f2015': dict(train=(2010, 2013), dev=(2014, 2014), val=(2015, 2015)),
    'f2016': dict(train=(2010, 2014), dev=(2015, 2015), val=(2016, 2016)),
    'f2017': dict(train=(2010, 2015), dev=(2016, 2016), val=(2017, 2017)),
}
# The extended-history world (data/processed/ext, built by ext_world.py: prices from 1999, panel from 2000, the
# same scripts run from that directory) has its own folds, with val years 2005..2013. Which world a process is
# in is decided by its working directory: the extended one has the marker file below.
EXT_WORLD = os.path.exists('data/processed/panel/.ext_world')
FOLD_YEARS_EXT = {f'x{y}': dict(train=(2001, y - 2), dev=(y - 1, y - 1), val=(y, y)) for y in range(2005, 2014)}
if EXT_WORLD:
    FOLD_YEARS = FOLD_YEARS_EXT
WF_FOLDS = list(FOLD_YEARS)
ALL_FOLDS = WF_FOLDS + ([] if EXT_WORLD else ['real'])
SEEDS = (0, 1, 2)
FORECASTER = ['--encoder', 'gru', '--news', '--epochs', '40', '--steps', '100', '--bs', '2048', '--lr', '0.0003',
              '--patience', '5']                              # the milestone's gru_news settings (runs.jsonl)


def fold_weeks(P, fold):
    """{split: week indices} of a fold; never contains a week of the test split."""
    days = P.days[P.dec_idx]
    out = {}
    if fold in ('real', 'realX'):                             # realX (extended world): training weeks from 2001
        for s in ('train', 'dev', 'val'):
            a, b = (pd.Timestamp(x) for x in REAL[s])
            if fold == 'realX' and s == 'train':
                a = pd.Timestamp('2001-01-01')
            out[s] = np.where((days >= a) & (days <= b))[0]
        return out
    yrs = np.asarray(days.year)
    for s, (y0, y1) in FOLD_YEARS[fold].items():
        out[s] = np.where((yrs >= y0) & (yrs <= y1))[0][:-1]
    return out


def patch_splits(P, fold):
    """Point common.SPLITS at the fold (in place), so the project's scripts run on it unchanged."""
    days = P.days[P.dec_idx]
    new = {s: (str(days[w[0]].date()), str(days[w[-1]].date())) for s, w in fold_weeks(P, fold).items()}
    new['test'] = new['val']                                 # nothing may read 2021-2023
    C.SPLITS.clear()
    C.SPLITS.update(new)
    return new


def fc_path(fold, seed, alpha=False):
    if fold == 'real':
        return f'data/processed/forecasts/gru_news{"_alpha_mse" if alpha else ""}_s{seed}.npz'
    return f'{FC_DIR}/gru_news_{fold}{"_alpha_mse" if alpha else ""}_s{seed}.npz'


def ck_path(fold, seed, alpha=False):
    tag = 'gru_news' if fold == 'real' else f'gru_news_{fold}'
    return f'data/processed/models/forecaster_{tag}{"_alpha_mse" if alpha else ""}_s{seed}.pt'


def fold_forecasts(fold, split, seeds=SEEDS):
    """Seed-mean forecasts on a fold's split: sigma (W,N) of the risk model, alpha (W,N) of the return model."""
    vol = [np.load(fc_path(fold, s)) for s in seeds]
    al = [np.load(fc_path(fold, s, alpha=True)) for s in seeds]
    return dict(sigma=np.mean([f[f'{split}_sigma'] for f in vol], 0), mu=np.mean([f[f'{split}_mu'] for f in vol], 0),
                alpha=np.mean([f[f'{split}_alpha'] for f in al], 0))


def base_path(fold):
    return 'data/processed/forecasts/plugin_sigma_gru_news_base.npz' if fold == 'real' else f'{EXP_DATA}/base_{fold}.npz'


def forecast(fold, seed, target):
    """Refit the milestone's GRU + news forecaster on a fold (forecaster.py, unchanged, on patched splits)."""
    import torch
    import forecaster as F
    assert fold in FOLD_YEARS
    P = C.load_panel()
    splits = patch_splits(P, fold)
    log = C.log_run
    C.log_run = lambda path, config, results: log(f'{EXP_OUT}/runs.jsonl', dict(config, fold=fold), results)
    os.makedirs(FC_DIR, exist_ok=True)
    os.makedirs(EXP_OUT, exist_ok=True)
    F.OUT = FC_DIR
    sys.argv = ['forecaster.py', *FORECASTER, '--seed', str(seed), '--tag', f'_{fold}'] + \
        (['--target', 'alpha', '--mu_loss', 'mse'] if target == 'alpha' else [])
    F.main()
    path = fc_path(fold, seed, alpha=target == 'alpha')
    out = dict(np.load(path))
    for k in [k for k in out if k.startswith('test_')]:       # a copy of val under patched splits
        del out[k]
    if target == 'vol':                                       # in-sample train forecasts, as forecast_train_weeks.py
        ck = torch.load(ck_path(fold, seed), map_location='cuda')
        data = F.Data(P, 'cuda', news=True)
        data.mean, data.std = ck['mean'].cuda(), ck['std'].cuda()
        model = F.Encoder('gru', data.F).cuda()
        model.load_state_dict(ck['state'])
        mu, sig, _, _ = F.predict(model, data, *data.points('train', [0]))
        N = P.univ.shape[1]
        out['train_mu'], out['train_sigma'] = mu.reshape(-1, N), sig.reshape(-1, N)
    np.savez_compressed(path, **out)
    print(fold, seed, target, splits, {k: v.shape for k, v in out.items()}, file=sys.stderr)


def embed(fold):
    """Last hidden state (64) of the fold's risk and return models (seed 0) on the fold's train/dev/val weeks:
    a frozen, pretrained summary of each stock's 60-day window for the rankers."""
    import torch
    import forecaster as F
    P = C.load_panel()
    patch_splits(P, fold)
    N, out = P.univ.shape[1], {}
    for kind in ('vol', 'alpha'):
        ck = torch.load(ck_path(fold, 0, alpha=kind == 'alpha'), map_location='cuda')
        data = F.Data(P, 'cuda', news=True)
        data.mean, data.std = ck['mean'].cuda(), ck['std'].cuda()
        model = F.Encoder('gru', data.F).cuda()
        model.load_state_dict(ck['state'])
        model.eval()
        for s in ('train', 'dev', 'val'):
            t, i = data.points(s, [0])
            hs = []
            with torch.no_grad():
                for k in range(0, len(t), 20_000):
                    hs.append(model.rnn(data.batch(t[k:k + 20_000], i[k:k + 20_000])[0])[0][:, -1])
            out[f'{s}_{kind}'] = torch.cat(hs).cpu().numpy().reshape(-1, N, 64).astype(np.float16)
    os.makedirs(EXP_DATA, exist_ok=True)
    np.savez_compressed(f'{EXP_DATA}/emb_{fold}.npz', **out)
    print(fold, {k: v.shape for k, v in out.items()}, file=sys.stderr)


def run_base(job):
    """The main baseline (sigma-only plug-in on the fold's risk forecasts) on one split and investor of a fold."""
    import baselines as B
    fold, split, gamma = job
    P = C.load_panel()
    patch_splits(P, fold)
    mu = B.train_moments(P)['mu_stock']                       # mean stock return of the fold's train weeks
    qp = B.PluginQP(P.univ.shape[1], 252, gamma, C.COST)
    weeks = fold_weeks(P, fold)[split]
    sig = fold_forecasts(fold, split)['sigma']
    row, rec = {w: k for k, w in enumerate(weeks)}, {}

    def pol(w, h, g, c):
        A, b = B.lw_factor(B.trailing(P, w), vol=sig[row[w]])
        return qp.solve(np.full(len(b), mu), A, b, h, P.fwd(w)[1].sum())
    C.backtest(P, weeks, pol, gamma, record=rec)
    return split, gamma, rec


def base(fold, check=False, procs=12):
    for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[v] = '1'
    if check:                                                 # real, dev, gamma 9: must equal the milestone file
        _, _, rec = run_base(('real', 'dev', 9))
        ref = np.load(base_path('real'))
        x = np.stack([rec[w][1] for w in sorted(rec)])
        print('real dev g9: max |x - milestone x| =', float(np.abs(x - ref['dev_g9_x']).max()),
              'weeks equal:', bool((np.array(sorted(rec)) == ref['dev_g9_weeks']).all()), file=sys.stderr)
        return
    assert fold in FOLD_YEARS
    jobs = [(fold, s, g) for s in ('train', 'dev', 'val') for g in C.GAMMAS]
    with get_context('spawn').Pool(procs) as p:
        out = p.map(run_base, jobs, chunksize=1)
    save = {}
    for split, g, rec in out:
        ws = sorted(rec)
        save[f'{split}_g{g}_weeks'] = np.array(ws)
        save[f'{split}_g{g}_h'] = np.stack([rec[w][0] for w in ws])
        save[f'{split}_g{g}_x'] = np.stack([rec[w][1] for w in ws])
    np.savez_compressed(base_path(fold), **save)
    print(fold, 'base saved:', {s: save[f'{s}_g3_x'].shape for s in ('train', 'dev', 'val')}, file=sys.stderr)


def run_all():
    os.makedirs(f'{EXP_OUT}/logs', exist_ok=True)

    def sh(args):
        name = '_'.join(a.strip('-') for a in args)
        with open(f'{EXP_OUT}/logs/folds_{name}.log', 'w') as f:
            return name, subprocess.run([sys.executable, __file__, *args], stdout=f, stderr=subprocess.STDOUT).returncode

    fc = [['forecast', '--fold', f, '--seed', str(s), '--target', t] for f in WF_FOLDS for s in SEEDS
          for t in ('vol', 'alpha') if not os.path.exists(fc_path(f, s, alpha=t == 'alpha'))]
    par = int(os.environ.get('EXP_PAR', 6))                    # forecasters at once (about 3 GB of GPU memory each)
    with ThreadPoolExecutor(par) as ex:
        print(list(ex.map(sh, fc)), file=sys.stderr)
    with ThreadPoolExecutor(min(par, 5)) as ex:
        print(list(ex.map(sh, [['embed', '--fold', f] for f in ALL_FOLDS
                               if not os.path.exists(f'{EXP_DATA}/emb_{f}.npz')])), file=sys.stderr)
    for f in WF_FOLDS:
        if not os.path.exists(base_path(f)):
            print(sh(['base', '--fold', f]), file=sys.stderr)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['all', 'forecast', 'embed', 'base'])
    ap.add_argument('--fold', default='')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--target', default='vol', choices=['vol', 'alpha'])
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.mode == 'all':
        run_all()
    elif a.mode == 'forecast':
        forecast(a.fold, a.seed, a.target)
    elif a.mode == 'embed':
        embed(a.fold)
    else:
        base(a.fold, a.check)
