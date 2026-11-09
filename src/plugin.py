"""Plug-in mean-variance QP on learned forecasts, and plug-in weights on training weeks for the ranker.

  python src/plugin.py eval  --encoders gru,lstm,transformer,cnn   (val; seed-averaged forecasts)
      plugin_<enc>        mu = forecast mean (simple-return approx mu + sigma^2/2), Sigma = Ledoit-Wolf
                          correlation rescaled to the forecast vols
      plugin_<enc>_risk   mu = training mean stock return (no skill), same forecast-vol Sigma
      plugin_<enc>_alpha  mu = training mean + alpha from the separate return model (<enc>_alpha_mse, seed
                          average; enc = linear uses linear_alpha.npz with GRU vols), same forecast-vol Sigma
  --modes full,risk,alpha selects the variants.
  python src/plugin.py base [--sigma gru_news]   (train/dev/val base weights and holdings for ranker.py:
      no-skill plug-in, or the sigma-only plug-in with that encoder's forecast vols; train-week forecasts are
      in-sample, see forecast_train_weeks.py)
"""
import argparse
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import baselines as B
import common as C

OUT = 'data/processed/results'


def forecasts(enc, split, seeds=(0, 1, 2)):
    fs = [np.load(f'data/processed/forecasts/{enc}_s{s}.npz') for s in seeds]
    mu = np.mean([f[f'{split}_mu'] for f in fs], 0)
    sig = np.mean([f[f'{split}_sigma'] for f in fs], 0)
    return mu + sig ** 2 / 2, sig


def alphas(enc, split, seeds=(0, 1, 2)):
    if enc == 'linear':
        return np.load('data/processed/forecasts/linear_alpha.npz')[f'{split}_alpha']
    return np.mean([np.load(f'data/processed/forecasts/{enc}_alpha_mse_s{s}.npz')[f'{split}_alpha']
                    for s in seeds], 0)


def run_eval(args):
    enc, mode, gamma = args
    P = C.load_panel()
    M = B.train_moments(P)
    weeks = P.weeks('val')
    mu, sig = forecasts('gru' if enc == 'linear' else enc, 'val')
    if mode == 'alpha':
        mu = M['mu_stock'] + alphas(enc, 'val')
    elif mode == 'risk':
        mu = np.full_like(sig, M['mu_stock'])
    row = {w: k for k, w in enumerate(weeks)}
    qp = B.PluginQP(P.univ.shape[1], 252, gamma, C.COST)

    def pol(w, h, g, c):
        k = row[w]
        A, b = B.lw_factor(B.trailing(P, w), vol=sig[k])
        return qp.solve(mu[k], A, b, h, P.fwd(w)[1].sum())
    return C.backtest(P, weeks, pol, gamma, name=f'plugin_{enc}' + ('' if mode == 'full' else f'_{mode}'))


def run_base(args):
    split, gamma, sigma_enc = args
    P = C.load_panel()
    M = B.train_moments(P)
    qp = B.PluginQP(P.univ.shape[1], 252, gamma, C.COST)
    rec = {}
    if sigma_enc:
        sig = forecasts(sigma_enc, split)[1]
        row = {w: k for k, w in enumerate(P.weeks(split))}

    def pol(w, h, g, c):
        vol = sig[row[w]] if sigma_enc else None
        A, b = B.lw_factor(B.trailing(P, w), vol=vol)
        return qp.solve(np.full(len(b), M['mu_stock']), A, b, h, P.fwd(w)[1].sum())
    C.backtest(P, P.weeks(split), pol, gamma, record=rec)
    return split, gamma, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['eval', 'base'])
    ap.add_argument('--encoders', default='gru,lstm,transformer,cnn')
    ap.add_argument('--modes', default='full,risk')
    ap.add_argument('--tag', default='')
    ap.add_argument('--sigma', default='', help='base mode: use this encoder\'s forecast vols (sigma-only plug-in)')
    a = ap.parse_args()
    if a.mode == 'eval':
        jobs = [(e, m, g) for e in a.encoders.split(',') for m in a.modes.split(',') for g in C.GAMMAS]
        with Pool(8) as p:
            df = pd.concat(p.map(run_eval, jobs), ignore_index=True)
        df.to_parquet(f'{OUT}/plugin{a.tag}_val.parquet', index=False)
        summ = pd.DataFrame([dict(strategy=s, gamma=g, **C.summarize(d)) for (s, g), d in df.groupby(['strategy', 'gamma'])])
        summ.to_csv(f'{OUT}/plugin{a.tag}_val_summary.csv', index=False)
        C.log_run(f'{OUT}/runs.jsonl', dict(script='plugin.py eval', encoders=a.encoders, modes=a.modes, seeds=[0, 1, 2]),
                  summ.to_dict('records'))
        print(summ.round(4).to_string(index=False), file=sys.stderr)
    else:
        jobs = [(s, g, a.sigma) for s in ('train', 'dev', 'val') for g in C.GAMMAS]
        with Pool(12) as p:
            out = p.map(run_base, jobs)
        save = {}
        for split, g, rec in out:
            ws = sorted(rec)
            save[f'{split}_g{g}_weeks'] = np.array(ws)
            save[f'{split}_g{g}_h'] = np.stack([rec[w][0] for w in ws])
            save[f'{split}_g{g}_x'] = np.stack([rec[w][1] for w in ws])
        name = f'plugin_sigma_{a.sigma}_base' if a.sigma else 'plugin_const_base'
        np.savez_compressed(f'data/processed/forecasts/{name}.npz', **save)
        print('saved', len(save), 'arrays', file=sys.stderr)


if __name__ == '__main__':
    main()
