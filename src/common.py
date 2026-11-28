"""Shared panel loading, splits, profiles, backtest and metrics.

Every strategy is evaluated by `backtest`: weekly decisions, buy-and-hold within the week (positions drift),
proportional costs on turnover at each rebalance, and the per-week realized utility
    U_t = sum_d R_{t,d} - (gamma/2) sum_d R_{t,d}^2 - cost * sum_i |w_i - h_i|,
the same quantity the learned ranker is trained on. CE = 52 * mean(U_t) (annualized certainty equivalent).
"""
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

PANEL = 'data/processed/panel/panel.npz'
GAMMAS = [3, 9, 18, 35]          # SPY/cash equity shares ~100/59/30/15% on 2010-2018 (mu/sigma^2 = 5.32)
COST = 0.0010                    # 10 bp per side
MAX_W = 0.10                     # per-stock cap
SPLITS = {                       # by decision date; holding period ends before the next split starts
    'train': ('2010-01-01', '2017-12-22'),
    'dev':   ('2018-01-05', '2018-12-21'),   # early stopping only
    'val':   ('2019-01-04', '2020-06-12'),   # reported in the milestone
    'test':  ('2021-01-08', '2023-11-24'),   # untouched until the final report
}
H = 5                            # holding period in trading days


@dataclass
class Panel:
    days: pd.DatetimeIndex
    tickers: np.ndarray
    ret: np.ndarray
    logrange: np.ndarray
    logdv: np.ndarray
    valid: np.ndarray
    spy_ret: np.ndarray
    rf: np.ndarray
    dec_idx: np.ndarray
    univ: np.ndarray

    def weeks(self, split):
        a, b = (pd.Timestamp(x) for x in SPLITS[split])
        d = self.days[self.dec_idx]
        return np.where((d >= a) & (d <= b))[0]

    def fwd(self, w):
        """Next-H-day returns (H, N) of the universe at week w, plus rf (H,)."""
        t = self.dec_idx[w]
        return self.ret[t + 1:t + 1 + H][:, self.univ[w]], self.rf[t + 1:t + 1 + H]


def load_panel():
    P = np.load(PANEL, allow_pickle=True)
    return Panel(pd.to_datetime(P['days']), P['tickers'], P['ret'], P['logrange'], P['logdv'], P['valid'],
                 P['spy_ret'], P['rf'], P['dec_idx'], P['univ'])


def hold_week(w, r, rf):
    """Buy-and-hold for one week. w: (N,) stock weights, rest in cash. Returns daily R (H,), end weights."""
    v = w[None, :] * np.cumprod(1 + r, axis=0)
    cash = (1 - w.sum()) * np.cumprod(1 + rf)
    tot = v.sum(1) + cash
    R = tot / np.concatenate([[1.0], tot[:-1]]) - 1
    return R, v[-1] / tot[-1]


def backtest(panel, weeks, policy, gamma, cost=COST, name='', record=None, cap=MAX_W):
    """policy(w, h, gamma, cost) -> stock weights (N,) for universe panel.univ[w]; h = current holdings there.
    Weights above cap are cut to cap and the excess is held as cash (cap=None: not enforced); max_w is the largest
    weight the policy asked for, so a policy that breaks the cap stays visible. pen is the variance penalty in U;
    dloss is the sum of the week's daily losses, so a loss-averse score U - kappa * dloss can be computed later.
    If record is a dict, record[w] = (h, x) is stored for every week."""
    hold = {}                                         # ticker index -> weight after drift
    rows = []
    for w in weeks:
        u = panel.univ[w]
        h = np.array([hold.get(int(i), 0.0) for i in u])
        sold_outside = sum(v for k, v in hold.items() if k not in set(u.tolist()))
        x = np.clip(policy(w, h, gamma, cost), 0, None)
        if x.sum() > 1:
            x = x / x.sum()
        max_w = float(x.max())
        if cap is not None:
            x = np.minimum(x, cap)
        if record is not None:
            record[w] = (h.astype(np.float32), x.astype(np.float32))
        turnover = np.abs(x - h).sum() + sold_outside
        r, rf = panel.fwd(w)
        R, end = hold_week(x, r, rf)
        tc = cost * turnover
        pen = gamma / 2 * (R ** 2).sum()
        U = R.sum() - pen - tc
        hold = {int(i): float(e) for i, e in zip(u, end) if e > 1e-8}
        rows.append(dict(week=w, date=panel.days[panel.dec_idx[w]], R=np.prod(1 + R) - 1 - tc, U=U,
                         rf=np.prod(1 + rf) - 1, turnover=turnover, invested=x.sum(), n_pos=int((x > 1e-4).sum()),
                         max_w=max_w, pen=pen, dloss=float(np.maximum(-R, 0).sum())))
    df = pd.DataFrame(rows)
    df['strategy'], df['gamma'] = name, gamma
    return df


def summarize(df):
    R, U = df.R.to_numpy(), df.U.to_numpy()
    ex = R - df.rf.to_numpy()
    return dict(CE=52 * U.mean(), CE_ex=52 * (U - df.rf).mean(), ann_ret=52 * R.mean(), ann_vol=np.sqrt(52) * R.std(),
                sharpe=np.sqrt(52) * ex.mean() / (ex.std() + 1e-12), turnover=df.turnover.mean(),
                invested=df.invested.mean(), n_pos=df.n_pos.mean(),
                max_w=float(df.max_w.max()) if 'max_w' in df else np.nan,
                maxdd=float((np.cumprod(1 + R) / np.maximum.accumulate(np.cumprod(1 + R)) - 1).min()))


def block_bootstrap_diff(u_a, u_b, block=4, reps=2000, seed=0):
    """Paired moving-block bootstrap of 52 * mean(u_a - u_b). Returns (mean, lo95, hi95)."""
    d = np.asarray(u_a) - np.asarray(u_b)
    n = len(d)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    m = 52 * d[idx].mean(1)
    return 52 * d.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)


def log_run(path, config, results):
    with open(path, 'a', buffering=1 << 20) as f:               # one write per run: safe for parallel sweeps
        f.write(json.dumps(dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), splits=SPLITS, config=config,
                                results=results), default=str) + '\n')
