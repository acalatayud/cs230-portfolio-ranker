"""Non-learned baselines on a split (default: val). Writes per-week rows and a summary table.

  cash            all cash
  spy_cash        SPY + cash, equity share min(1, mu/(gamma*sigma^2)) from training-period SPY moments
  ew              1/N over the universe, fully invested (goal-blind)
  ew_cash         1/N scaled by min(1, mu/(gamma*sigma^2)) from training-period moments of the 1/N portfolio
  markowitz       PyPortfolioOpt: 252-day historical mean, Ledoit-Wolf covariance, cash asset, 10% cap,
                  transaction-cost term, max_quadratic_utility(risk_aversion=gamma)
  plugin_const    plug-in mean-variance QP with no-skill forecasts: the same mu for every stock (training mean),
                  Ledoit-Wolf covariance; the reference for plug-ins with learned forecasts (see plugin.py)
"""
import argparse
import os
import sys
from multiprocessing import Pool

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf_shrinkage

import common as C

OUT = 'data/processed/results'


def train_moments(P):
    """Training-period weekly moments of SPY and of the 1/N universe portfolio, and the mean stock return."""
    rows = []
    for w in P.weeks('train'):
        r, rf = P.fwd(w)
        t = P.dec_idx[w]
        spy = P.spy_ret[t + 1:t + 1 + C.H]
        Rew, _ = C.hold_week(np.full(r.shape[1], 1 / r.shape[1]), r, rf)
        rows.append(dict(spy_ex=np.prod(1 + spy) - 1 - rf.sum(), spy_v=(spy ** 2).sum(),
                         ew_ex=np.prod(1 + Rew) - 1 - rf.sum(), ew_v=(Rew ** 2).sum(),
                         stock=(np.prod(1 + r, axis=0) - 1).mean()))
    m = pd.DataFrame(rows).mean()
    return dict(spy_ratio=m.spy_ex / m.spy_v, ew_ratio=m.ew_ex / m.ew_v, mu_stock=m.stock)


def trailing(P, w, n=252):
    t = P.dec_idx[w]
    return P.ret[t - n + 1:t + 1][:, P.univ[w]]


class PluginQP:
    """max mu'w + rf_w (1 - 1'w) - gamma/2 w'Sigma w - cost |w - h|_1,  0 <= w <= MAX_W, 1'w <= 1,
    with Sigma = A'A + diag(b^2) (Ledoit-Wolf in factor form). Compiled once, parameters updated weekly."""

    def __init__(self, N, n_obs, gamma, cost):
        self.w = cp.Variable(N, nonneg=True)
        self.mu, self.h, self.b = cp.Parameter(N), cp.Parameter(N), cp.Parameter(N, nonneg=True)
        self.A, self.rfw = cp.Parameter((n_obs, N)), cp.Parameter()
        risk = cp.sum_squares(self.A @ self.w) + cp.sum_squares(cp.multiply(self.b, self.w))
        obj = self.mu @ self.w + self.rfw * (1 - cp.sum(self.w)) - gamma / 2 * risk \
            - cost * cp.norm1(self.w - self.h)
        self.prob = cp.Problem(cp.Maximize(obj), [self.w <= C.MAX_W, cp.sum(self.w) <= 1])

    def solve(self, mu, A, b, h, rfw):
        self.mu.value, self.A.value, self.b.value, self.h.value, self.rfw.value = mu, A, b, h, rfw
        self.prob.solve(solver=cp.CLARABEL)
        return np.asarray(self.w.value).clip(0)


def lw_factor(X, vol=None):
    """Weekly Ledoit-Wolf covariance of daily returns X (n, N) as (A, b) with Sigma = A'A + diag(b^2).
    If vol (N,) is given, shrink the correlation matrix instead and rescale it to these weekly vols."""
    n = X.shape[0]
    Xc = X - X.mean(0)
    if vol is None:
        delta = ledoit_wolf_shrinkage(Xc, assume_centered=True)
        m = (Xc ** 2).mean(0).mean()
        return np.sqrt(C.H * (1 - delta) / n) * Xc, np.full(X.shape[1], np.sqrt(C.H * delta * m))
    Z = Xc / (Xc.std(0) + 1e-8)
    delta = ledoit_wolf_shrinkage(Z, assume_centered=True)
    return np.sqrt((1 - delta) / n) * Z * vol, np.sqrt(delta) * vol


def run_one(args):
    name, gamma, split = args
    P = C.load_panel()
    M = train_moments(P)
    weeks = P.weeks(split)
    if name == 'cash':
        pol = lambda w, h, g, c: np.zeros(P.univ.shape[1])
    elif name == 'ew':
        pol = lambda w, h, g, c: np.full(P.univ.shape[1], 1 / P.univ.shape[1])
    elif name == 'ew_cash':
        s = min(1.0, M['ew_ratio'] / gamma)
        pol = lambda w, h, g, c: np.full(P.univ.shape[1], s / P.univ.shape[1])
    elif name == 'spy_cash':
        return spy_cash(P, weeks, gamma, min(1.0, M['spy_ratio'] / gamma))
    elif name == 'plugin_const':
        qp = PluginQP(P.univ.shape[1], 252, gamma, C.COST)

        def pol(w, h, g, c):
            A, b = lw_factor(trailing(P, w))
            return qp.solve(np.full(len(b), M['mu_stock']), A, b, h, P.fwd(w)[1].sum())
    elif name == 'markowitz':
        pol = markowitz_policy(P)
    return C.backtest(P, weeks, pol, gamma, name=name)


def markowitz_policy(P):
    from pypfopt import EfficientFrontier, expected_returns, objective_functions, risk_models

    def pol(w, h, gamma, cost):
        X = pd.DataFrame(trailing(P, w))
        mu = expected_returns.mean_historical_return(X, returns_data=True, compounding=False, frequency=C.H)
        S = risk_models.CovarianceShrinkage(X, returns_data=True, frequency=C.H).ledoit_wolf()
        N = X.shape[1]
        rfw = P.fwd(w)[1].sum()
        mu_x = np.append(mu.to_numpy(), rfw)
        S_x = np.zeros((N + 1, N + 1))
        S_x[:N, :N] = S.to_numpy()
        S_x[N, N] = 1e-10
        ef = EfficientFrontier(mu_x, S_x, weight_bounds=[(0, C.MAX_W)] * N + [(0, 1)], solver='CLARABEL')
        ef.add_objective(objective_functions.transaction_cost, w_prev=np.append(h, 1 - h.sum()), k=cost)
        ef.max_quadratic_utility(risk_aversion=gamma)
        return np.asarray(list(ef.clean_weights(cutoff=1e-6).values()))[:N]
    return pol


def spy_cash(P, weeks, gamma, share):
    rows, h = [], 0.0
    for w in weeks:
        t = P.dec_idx[w]
        spy, rf = P.spy_ret[t + 1:t + 1 + C.H], P.rf[t + 1:t + 1 + C.H]
        R, end = C.hold_week(np.array([share]), spy[:, None], rf)
        tc = C.COST * abs(share - h)
        rows.append(dict(week=w, date=P.days[t], R=np.prod(1 + R) - 1 - tc,
                         U=R.sum() - gamma / 2 * (R ** 2).sum() - tc, rf=np.prod(1 + rf) - 1,
                         turnover=abs(share - h), invested=share, n_pos=1))
        h = float(end[0])
    df = pd.DataFrame(rows)
    df['strategy'], df['gamma'] = 'spy_cash', gamma
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', default='val')
    ap.add_argument('--names', default='cash,spy_cash,ew,ew_cash,plugin_const,markowitz')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    jobs = [(n, g, a.split) for n in a.names.split(',') for g in C.GAMMAS]
    with Pool(min(len(jobs), 8)) as p:
        dfs = p.map(run_one, jobs)
    df = pd.concat(dfs, ignore_index=True)
    df.to_parquet(f'{OUT}/baselines{a.tag}_{a.split}.parquet', index=False)
    summ = pd.DataFrame([dict(strategy=s, gamma=g, **C.summarize(d)) for (s, g), d in df.groupby(['strategy', 'gamma'])])
    summ.to_csv(f'{OUT}/baselines{a.tag}_{a.split}_summary.csv', index=False)
    C.log_run(f'{OUT}/runs.jsonl', dict(script='baselines.py', split=a.split, names=a.names, gammas=C.GAMMAS,
                                         cost=C.COST, max_w=C.MAX_W, moments=train_moments(C.load_panel())),
              summ.to_dict('records'))
    with pd.option_context('display.width', 200, 'display.max_rows', 100):
        print(summ.round(4).to_string(index=False), file=sys.stderr)


if __name__ == '__main__':
    main()
