"""Linear return baseline: ridge regression of the cross-sectionally demeaned next 5-day log return on the 9
classic trailing stock signals of ranker.stock_features (volatility 20/60d, momentum 5/20/60d and 12-1m, beta,
max return, liquidity; z-scored within each week). Fit on train weeks only.
Writes data/processed/forecasts/linear_alpha.npz ({split}_alpha) and a runs.jsonl line with weekly rank ICs.
"""
import numpy as np
from scipy.stats import spearmanr

import common as C
from ranker import stock_features

NAMES = ['vol20', 'vol60', 'mom5', 'mom20', 'mom60', 'mom12_1', 'beta60', 'max20', 'liquidity']
LAM = 1.0


def target(P, w):
    t, u = P.dec_idx[w], P.univ[w]
    y = np.log1p(P.ret[t + 1:t + 1 + C.H][:, u]).sum(0)
    return np.clip(y - y.mean(), -0.3, 0.3)


def ic(pred, ys):
    v = np.array([spearmanr(p, y)[0] for p, y in zip(pred, ys)])
    return dict(ic=float(v.mean()), ic_t=float(v.mean() / v.std() * np.sqrt(len(v))), n_weeks=len(v))


def main():
    P = C.load_panel()
    data = {s: ([stock_features(P, w) for w in P.weeks(s)], [target(P, w) for w in P.weeks(s)])
            for s in ('train', 'dev', 'val', 'test')}
    X, y = np.concatenate(data['train'][0]), np.concatenate(data['train'][1])
    beta = np.linalg.solve(X.T @ X + LAM * len(X) * 1e-3 * np.eye(X.shape[1]), X.T @ y)
    res, save = dict(coef=dict(zip(NAMES, np.round(beta, 6).tolist()))), {}
    for s, (Xs, ys) in data.items():
        pred = [x @ beta for x in Xs]
        save[f'{s}_alpha'] = np.stack(pred).astype(np.float32)
        if s != 'test':
            res[s] = dict(ic(pred, ys), alpha_cs_std=float(np.mean([p.std() for p in pred])))
    np.savez_compressed('data/processed/forecasts/linear_alpha.npz', **save)
    C.log_run('data/processed/results/runs.jsonl', dict(script='linear_alpha.py', features=NAMES, ridge=LAM), res)
    print(res)


if __name__ == '__main__':
    main()
