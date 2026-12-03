"""Baselines on the panel, all point in time.

  Markowitz   max mu'w + c (1 - 1'w) - gamma/2 w'Sigma w - cost |w - h|_1, 0 <= w <= 10%, 1'w <= 1, along its own
              holdings (cost-aware), c = cash return known at the decision. Sigma = Ledoit-Wolf correlations of the
              last 252 days rescaled to the weekly volatility forecast sigma_hat (or plain Ledoit-Wolf covariance),
              in factor form A'A + diag(b^2).
              mu: no skill = the average weekly stock return of all earlier years, the same for every stock;
              with return forecasts, mu_i = mu + IC sigma_i z_i, z the forecast z-scored across stocks and IC its
              rank IC over the previous year, clipped to [0, 0.10] (0: no skill, the no-skill portfolio).
  SPY + cash  equity share min(1, ratio / gamma), ratio fit on earlier years.
  Cash.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.covariance import ledoit_wolf_shrinkage

from .data import H, Panel

MAX_W = 0.10
MAX_IC = 0.10


def lw_factor(X: np.ndarray, vol: np.ndarray | None = None):
    """Weekly Ledoit-Wolf covariance of daily returns X (n, N) as (A, b), Sigma = A'A + diag(b^2). With vol (N,):
    shrink the correlation matrix and rescale to these weekly volatilities (main repo baselines.lw_factor)."""
    n = X.shape[0]
    Xc = X - X.mean(0)
    if vol is None:
        delta = ledoit_wolf_shrinkage(Xc, assume_centered=True)
        m = (Xc ** 2).mean(0).mean()
        return np.sqrt(H * (1 - delta) / n) * Xc, np.full(X.shape[1], np.sqrt(H * delta * m))
    Z = Xc / (Xc.std(0) + 1e-8)
    delta = ledoit_wolf_shrinkage(Z, assume_centered=True)
    return np.sqrt((1 - delta) / n) * Z * vol, np.sqrt(delta) * vol


def sigma_hat(P: Panel, w: int, key: str | None) -> np.ndarray | None:
    """Volatility forecast for week w's universe from P.extra[key] (W, T); trailing 20-day vol where missing.
    key None: no forecast (plain Ledoit-Wolf covariance)."""
    if key is None:
        return None
    t, idx = P.dec_idx[w], P.univ[w]
    trail = P.ret[t - 19:t + 1][:, idx].std(0) * np.sqrt(H)
    s = P.extra[key][w, idx]
    return np.where(np.isfinite(s) & (s > 0), s, np.maximum(trail, 1e-3))


def covariance(P: Panel, w: int, key: str | None):
    return lw_factor(P.trailing(w), sigma_hat(P, w, key))


class PluginQP:
    """The Markowitz QP, compiled once per universe size and gamma (parameters updated weekly)."""

    def __init__(self, N: int, n_obs: int, gamma: float, cost: float):
        import cvxpy as cp
        self.cp = cp
        self.w = cp.Variable(N, nonneg=True)
        self.mu, self.h, self.b = cp.Parameter(N), cp.Parameter(N), cp.Parameter(N, nonneg=True)
        self.A, self.rfw = cp.Parameter((n_obs, N)), cp.Parameter()
        risk = cp.sum_squares(self.A @ self.w) + cp.sum_squares(cp.multiply(self.b, self.w))
        obj = self.mu @ self.w + self.rfw * (1 - cp.sum(self.w)) - gamma / 2 * risk - cost * cp.norm1(self.w - self.h)
        self.prob = cp.Problem(cp.Maximize(obj), [self.w <= MAX_W, cp.sum(self.w) <= 1])

    def solve(self, mu, A, b, h, rfw) -> np.ndarray:
        self.mu.value, self.A.value, self.b.value, self.h.value, self.rfw.value = mu, A, b, h, rfw
        try:
            self.prob.solve(solver=self.cp.CLARABEL)
            x = np.asarray(self.w.value, dtype=float).clip(0)
        except Exception:                                  # solver failure: keep current holdings
            x = np.clip(h, 0, MAX_W)
        return x / x.sum() if x.sum() > 1 else x


class YearStats:
    """Point-in-time scalars: the no-skill mean weekly stock return and the SPY ratio from earlier years, and a
    return forecast's rank IC over the previous year."""

    def __init__(self, P: Panel):
        self.P = P
        self.stock, self.spy_ex, self.spy_v, self.year = [], [], [], []
        for w in range(P.n_weeks):
            r, rf = P.fwd(w)
            t, n = P.dec_idx[w], P.hold_len(w)
            spy = P.spy_ret[t + 1:t + 1 + n]
            self.stock.append(float((np.prod(1 + r, axis=0) - 1).mean()))
            self.spy_ex.append(float(np.prod(1 + spy) - 1 - rf.sum()))
            self.spy_v.append(float((spy ** 2).sum()))
            self.year.append(P.date(w).year)
        self.stock, self.spy_ex, self.spy_v = map(np.array, (self.stock, self.spy_ex, self.spy_v))
        self.year = np.array(self.year)
        self._ic: dict = {}

    def _past(self, w: int) -> np.ndarray:
        """Weeks whose holding period ended before week w's year starts (at least the first year)."""
        y = int(self.year[w])
        if ("past", y) not in self._ic:
            first = self.P.dec_idx[np.where(self.year == y)[0][0]]
            past = np.array([v for v in range(self.P.n_weeks) if self.year[v] < y
                             and self.P.dec_idx[v] + self.P.hold_len(v) <= first], dtype=int)
            self._ic[("past", y)] = past if len(past) >= 40 else np.where(self.year == self.year[0])[0]
        return self._ic[("past", y)]

    def mu(self, w: int) -> float:
        return float(self.stock[self._past(w)].mean())

    def spy_ratio(self, w: int) -> float:
        p = self._past(w)
        return float(self.spy_ex[p].mean() / self.spy_v[p].mean())

    def ic(self, w: int, key: str) -> float:
        """Rank IC of P.extra[key] over the previous calendar year's weeks, clipped to [0, MAX_IC]."""
        y = self.year[w]
        if (key, y) not in self._ic:
            ics = []
            for v in np.where(self.year == y - 1)[0]:
                a = self.P.extra[key][v, self.P.univ[v]]
                if np.isfinite(a).all():
                    r, _ = self.P.fwd(v)
                    ics.append(spearmanr(a, np.log1p(np.clip(r, -0.95, None)).sum(0)).statistic)
            self._ic[(key, y)] = float(np.clip(np.nanmean(ics), 0, MAX_IC)) if ics else 0.0
        return self._ic[(key, y)]


def expected_returns(P: Panel, w: int, stats: YearStats, sig: np.ndarray, alpha_key: str | None,
                     gate=None) -> np.ndarray:
    """mu + IC * sigma_i * z_i. The IC is the forecast's previous-year rank IC, or with a gate (panel/skill.py)
    its shrunk IC over all earlier weeks while the skill test is passed and 0 otherwise."""
    mu = np.full(P.n_stocks, stats.mu(w))
    if alpha_key is None:
        return mu
    a = P.extra[alpha_key][w, P.univ[w]]
    if not np.isfinite(a).any():
        return mu
    ic = gate.weight(w) if gate is not None else stats.ic(w, alpha_key)
    if ic <= 0:
        return mu
    a = np.where(np.isfinite(a), a, np.nanmean(a))
    z = (a - a.mean()) / (a.std() + 1e-12)
    return mu + ic * sig * z


def markowitz_policy(P: Panel, stats: YearStats, gamma: float, cost: float, sigma_key: str | None,
                     alpha_key: str | None = None, gate=None):
    qp = PluginQP(P.n_stocks, 252, gamma, cost)

    def policy(w, h, goal):
        A, b = covariance(P, w, sigma_key)
        sig = np.sqrt((A ** 2).sum(0) + b ** 2)
        return qp.solve(expected_returns(P, w, stats, sig, alpha_key, gate), A, b, h, P.cash_known(w))
    return policy


def spy_cash_weights(stats: YearStats, w: int, gamma: float) -> float:
    return float(min(1.0, max(stats.spy_ratio(w) / gamma, 0.0)))
