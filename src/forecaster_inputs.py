"""Do the forecasters do better on the raw price window than on the calculated daily features?

Three input sets (forecaster.py --inputs): calc = the calculated features of the milestone, raw = the raw window
(log open, high, low, close relative to the last close, dollar volume level, SPY path), both = the two together;
news features in all three. Two encoders (GRU, 1D CNN), the risk model and the return model, seeds 0-2, the
settings of run_sweep.sh. calc runs get the tag _cmp so the milestone forecasts stay in place.
    python src/forecaster_inputs.py --run [--jobs 3]     train, then summarize
    python src/forecaster_inputs.py                       summarize the runs in runs.jsonl
Outputs: data/processed/results/forecaster_inputs.csv (mean and standard deviation over seeds of the metrics
of the milestone's Table 2) and curves/forecaster_inputs_{vol,alpha}.png.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import curves as CV

OUT = 'data/processed/results'
COMMON = '--mu_loss mse --opt adam --steps 100 --epochs 40 --patience 5 --lr 3e-4 --news'
ENCODERS, INPUTS, TARGETS, SEEDS = ('gru', 'cnn'), ('calc', 'raw', 'both'), ('vol', 'alpha'), (0, 1, 2)
LABEL = {'calc': 'calculated features', 'raw': 'raw window', 'both': 'both'}


def tag(inputs):
    return '_cmp' if inputs == 'calc' else ''


def run_name(enc, inp, target, seed):
    return f'{target}_{enc}_news{"" if inp == "calc" else "_" + inp}{tag(inp)}_s{seed}'


def run(job):
    enc, inp, target, seed = job
    cmd = [sys.executable, 'src/forecaster.py', '--encoder', enc, '--seed', str(seed), '--target', target,
           '--inputs', inp, *COMMON.split()] + (['--tag', tag(inp)] if tag(inp) else [])
    with open(f'{OUT}/forecaster_inputs/{run_name(*job)}.log', 'w') as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    print(run_name(*job), 'done' if code == 0 else f'FAILED ({code})', file=sys.stderr)


def logged():
    """Last runs.jsonl entry of every (encoder, inputs, target, seed) of this comparison."""
    out = {}
    for line in open(f'{OUT}/runs.jsonl'):
        r = json.loads(line)
        c = r['config']
        if (c.get('script') == 'forecaster.py' and c.get('news') and 'inputs' in c
                and c.get('tag', '') == tag(c['inputs'])):
            out[(c['encoder'], c['inputs'], c['target'], c['seed'])] = r['results']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='store_true')
    ap.add_argument('--jobs', type=int, default=3)
    a = ap.parse_args()
    if a.run:
        os.makedirs(f'{OUT}/forecaster_inputs', exist_ok=True)
        jobs = [(e, i, t, s) for t in TARGETS for e in ENCODERS for i in INPUTS for s in SEEDS]
        with ThreadPoolExecutor(a.jobs) as ex:
            list(ex.map(run, jobs))
    res, rows = logged(), []
    ms = lambda v: dict(zip(('mean', 'sd'), (float(np.mean(v)), float(np.std(v)))))
    for e in ENCODERS:
        for i in INPUTS:
            vol = [res[(e, i, 'vol', s)] for s in SEEDS if (e, i, 'vol', s) in res]
            al = [res[(e, i, 'alpha', s)] for s in SEEDS if (e, i, 'alpha', s) in res]
            row = dict(encoder=e, inputs=i)
            for name, runs, get in (
                    ('risk_val_nll', vol, lambda r: r['val']['nll']), ('risk_val_vol_ic', vol, lambda r: r['val']['vol_ic']),
                    ('risk_dev_nll', vol, lambda r: r['dev']['nll']), ('risk_dev_vol_ic', vol, lambda r: r['dev']['vol_ic']),
                    ('risk_val_top_quintile_realized_over_forecast', vol, lambda r: r['val']['calib_by_vol_quintile'][4]),
                    ('risk_epoch_kept', vol, lambda r: r['best_epoch']),
                    ('return_train_ic', al, lambda r: r['train']['ic']), ('return_dev_ic', al, lambda r: r['dev']['ic']),
                    ('return_val_ic', al, lambda r: r['val']['ic']), ('return_epoch_kept', al, lambda r: r['best_epoch'])):
                if runs:
                    row.update({f'{name}_{k}' if k == 'sd' else name: v for k, v in ms([get(r) for r in runs]).items()})
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(f'{OUT}/forecaster_inputs.csv', index=False)
    for target, col, title, zero in (
            ('vol', 'loss', 'Risk model: Gaussian negative log-likelihood by epoch (lower is better)', False),
            ('alpha', 'ic', 'Return model: rank IC of forecast vs realized 5-day return by epoch', True)):
        frames = {}
        for e in ENCODERS:
            for i in INPUTS:
                files = [f'{OUT}/curves/forecaster_{run_name(e, i, target, s)}.csv' for s in SEEDS]
                files = [f for f in files if os.path.exists(f)]
                if files:
                    frames[f'{e.upper()}, {LABEL[i]}'] = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        if frames:
            CV.ablation_figure(frames, f'{OUT}/curves/forecaster_inputs_{target}.png', title, col=col, ncols=3, zero=zero)
    with pd.option_context('display.width', 250):
        print(tab.round(4).T.to_string())


if __name__ == '__main__':
    main()
