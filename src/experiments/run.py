"""Run experiment configurations: each is fitted on every fold and seed (core.run_job) and its results are saved.

    python src/experiments/run.py [--configs src/experiments/configs.json] [--only ID ...] [--device cuda]
configs.json holds the experiments behind the report, as {id: {group, family, name, seeds, config}}; core.py
describes what a configuration can contain. An experiment whose result file exists is skipped.
Outputs per experiment, in data/processed/results/experiments/:
    jobs/<id>.json      configuration and per-fold summaries (aggregate.py turns these into one table)
    jobs/<id>.npz       weekly utility minus the baseline's, per fold and split
    curves/<id>.csv     learning curves on train, train-dev, dev and val of every fold (.png: the real fold)
and the real fold's weights in data/processed/experiments/models/<id>_s<seed>.pt.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np

import folds as FD

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS, CURVES, MODELS = f'{FD.EXP_OUT}/jobs', f'{FD.EXP_OUT}/curves', f'{FD.EXP_DATA}/models'


def experiment_id(family, name, config, seeds):
    """family.name.hash: the id of a new configuration (the same configuration and seeds give the same id)."""
    key = json.dumps(dict(config=config, seeds=seeds, folds=None), sort_keys=True)
    clean = lambda s: re.sub(r'[^A-Za-z0-9_+-]', '-', str(s))
    return f'{clean(family)}.{clean(name)}.{hashlib.sha1(key.encode()).hexdigest()[:8]}'


def run_one(jid, spec, device='cuda'):
    import pandas as pd
    import torch
    import common as C
    import core as K
    import curves as CV
    import ranker as R
    K.load_families()
    job = dict(job_id=jid, family=spec.get('family', ''), name=spec.get('name', ''), tag=spec.get('group', ''),
               config=spec['config'], seeds=spec['seeds'])
    res, arrays, rows, cks = K.run_job(job, device)
    res['device'] = device
    np.savez_compressed(f'{JOBS}/{jid}.npz', **arrays)
    hist = pd.DataFrame(rows)
    hist.to_csv(f'{CURVES}/{jid}.csv', index=False)
    for seed, ck in cks.items():
        torch.save(ck, f'{MODELS}/{jid}_s{seed}.pt')
    try:
        real = hist[hist.fold == 'real']
        if len(real):
            CV.ranker_figure(real, f'{CURVES}/{jid}.png', f"{jid}: real fold, scored with the baseline's holdings",
                             C.GAMMAS, C.MAX_W, subtitle=json.dumps(job['config'])[:230])
    except Exception:
        print('figure failed:', traceback.format_exc(), file=sys.stderr)
    with open(f'{JOBS}/{jid}.json.tmp', 'w') as f:
        json.dump(res, f)
    os.rename(f'{JOBS}/{jid}.json.tmp', f'{JOBS}/{jid}.json')
    C.log_run(f'{FD.EXP_OUT}/runs.jsonl',
              dict(script='experiments/run.py', job_id=jid, family=res['family'], name=res['name'], config=job['config'],
                   seeds=job['seeds'], fold_years=FD.FOLD_YEARS, real_splits=FD.REAL, train_dev=0.1,
                   train_dev_seed=R.TD_SEED, gammas=C.GAMMAS, cost=C.COST),
              dict(params=res.get('params'), minutes=res['minutes'], train=res['train'],
                   dCE={f: {s: v['dCE'] for s, v in d.items()} for f, d in res['folds'].items()}))
    print('done', jid, '%.1f min' % res['minutes'], file=sys.stderr)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', default=f'{HERE}/configs.json')
    ap.add_argument('--only', nargs='*', default=None, help='experiment ids (default: every one in the file)')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    for d in (JOBS, CURVES, MODELS):
        os.makedirs(d, exist_ok=True)
    for jid, spec in json.load(open(a.configs)).items():
        if (a.only and jid not in a.only) or os.path.exists(f'{JOBS}/{jid}.json'):
            continue
        run_one(jid, spec, a.device)
