"""Backtest on the panel: weekly decisions, buy-and-hold until the next decision (positions drift), costs on
turnover (including stocks sold because they left the universe), and the investor score
    U = sum_d R_d - gamma/2 sum_d R_d^2 - kappa sum_d max(-R_d, 0) - sum_i c_i |w_i - h_i|,
CE = 52 mean(U). Paired block bootstrap for differences, Holm correction across investors."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from ..goals import Goal
from .data import Panel

COST = 0.001                            # 10 bp per unit of turnover


def hold_week(x: np.ndarray, r: np.ndarray, rf: np.ndarray):
    """Buy-and-hold for one week: x (N,) stock weights (rest cash), r (n, N), rf (n,).
    Returns daily portfolio returns (n,) and end-of-week weights (N,)."""
    v = x[None, :] * np.cumprod(1 + r, axis=0)
    cash = (1 - x.sum()) * np.cumprod(1 + rf)
    tot = v.sum(1) + cash
    R = tot / np.concatenate([[1.0], tot[:-1]]) - 1
    return R, v[-1] / tot[-1]


def cost_vector(P: Panel, cost: float = COST, illiquid_cost: float | None = None, liquid_n: int = 500):
    """Per-stock trading cost by universe rank: `cost` for the liquid_n most traded, `illiquid_cost` beyond
    (the 1000-stock robustness check). Returns a function w -> (N,) costs."""
    N = P.n_stocks
    c = np.full(N, cost)
    if illiquid_cost is not None and N > liquid_n:
        c[liquid_n:] = illiquid_cost
    return _Costs(c)


class _Costs:
    """w -> (N,) costs; a class rather than a lambda so spawned worker processes can receive it."""

    def __init__(self, c: np.ndarray):
        self.c = c

    def __call__(self, w: int) -> np.ndarray:
        return self.c


Policy = Callable[[int, np.ndarray, Goal], np.ndarray]      # (week, holdings in its universe, goal) -> weights


def backtest(P: Panel, weeks, policy: Policy, goal: Goal, name: str = "", costs=None, start_hold=None,
             record: dict | None = None) -> pd.DataFrame:
    """One investor following `policy` over consecutive weeks from all cash (or start_hold: {ticker: weight}).
    record[w] = x is filled when a dict is given."""
    costs = costs or cost_vector(P)
    hold = dict(start_hold or {})
    rows = []
    for w in weeks:
        u = P.univ[w]
        members = set(u.tolist())
        h = np.array([hold.get(int(i), 0.0) for i in u])
        sold_outside = sum(v for k, v in hold.items() if k not in members)
        x = np.clip(np.asarray(policy(w, h, goal), dtype=float), 0, None)
        if x.sum() > 1:
            x = x / x.sum()
        if record is not None:
            record[w] = x.astype(np.float32)
        c = costs(w)
        tc = float((c * np.abs(x - h)).sum() + c[-1] * sold_outside)   # leavers: cost of the least liquid rank
        r, rf = P.fwd(w)
        R, end = hold_week(x, r, rf)
        U = R.sum() - goal.risk_aversion / 2 * (R ** 2).sum() - goal.loss_aversion * np.maximum(-R, 0).sum() - tc
        hold = {int(i): float(e) for i, e in zip(u, end, strict=True) if e > 1e-9}
        Rw = float(np.prod(1 + R) - 1 - tc)
        rows.append(dict(week=int(w), date=P.date(w), R=Rw, U=float(U), rf=float(np.prod(1 + rf) - 1),
                         turnover=float(np.abs(x - h).sum() + sold_outside), invested=float(x.sum()),
                         n_pos=int((x > 1e-4).sum()), breach=bool(Rw < -goal.weekly_loss_limit)))
    df = pd.DataFrame(rows)
    df["strategy"], df["goal"] = name, goal.name
    return df


def summarize(df: pd.DataFrame) -> dict:
    R, U = df["R"].to_numpy(), df["U"].to_numpy()
    ex = R - df["rf"].to_numpy()
    wealth = np.cumprod(1 + R)
    return dict(CE=52 * U.mean(), ann_ret=52 * R.mean(), ann_vol=np.sqrt(52) * R.std(),
                sharpe=np.sqrt(52) * ex.mean() / (ex.std() + 1e-12), turnover=df["turnover"].mean(),
                invested=df["invested"].mean(), n_pos=df["n_pos"].mean(), breach_rate=df["breach"].mean(),
                max_drawdown=float(-(wealth / np.maximum.accumulate(wealth) - 1).min()), weeks=len(df))


def block_bootstrap_diff(u_a, u_b, block: int = 4, reps: int = 2000, seed: int = 0):
    """Paired moving-block bootstrap of 52 mean(u_a - u_b): (difference, lo95, hi95, two-sided p)."""
    d = np.asarray(u_a) - np.asarray(u_b)
    n = len(d)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(reps, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    m = 52 * d[idx].mean(1)
    est = 52 * d.mean()
    centered = m - m.mean()                               # bootstrap distribution under "no difference"
    p = float(min(1.0, (np.abs(centered) >= abs(est)).mean() + 1 / reps))
    return est, float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), p


def holm(pvalues: list[float]) -> list[float]:
    """Holm-adjusted p-values (family-wise error across investors)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def consistency_violations(weights: dict, goals: list[Goal], var_fn) -> dict:
    """For ordered pairs (a more cautious than b) and weeks: share where a holds more of some stock than b
    ("stock"), share where a has more predicted variance ("variance", the milestone's V(w)), and either ("any").
    weights[(goal name, w)] = x; var_fn(w, x) = x' Sigma_w x."""
    from ..goals import more_cautious
    weeks = sorted({w for (_, w) in weights})
    n = stock = var = either = 0
    for w in weeks:
        for a in goals:
            for b in goals:
                if not more_cautious(a, b) or (a.name, w) not in weights or (b.name, w) not in weights:
                    continue
                xa, xb = weights[(a.name, w)], weights[(b.name, w)]
                s = bool((xa > xb + 1e-6).any())
                v = bool(var_fn(w, xa) > var_fn(w, xb) * (1 + 1e-6) + 1e-10)
                n, stock, var, either = n + 1, stock + s, var + v, either + (s or v)
    n = max(n, 1)
    return {"stock": stock / n, "variance": var / n, "any": either / n}
