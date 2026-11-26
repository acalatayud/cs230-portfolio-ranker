"""Base portfolio: argmax mu'w + r_cash (1 - 1'w) - gamma/2 w'Sigma w, 0 <= w <= cap, 1'w <= 1
(the main baseline without its trading-cost term)."""
from __future__ import annotations

import numpy as np


class BaseQP:
    def __init__(self, n: int):
        import cvxpy as cp
        self.n = n
        self.w = cp.Variable(n, nonneg=True)
        self.L = cp.Parameter((n, n))            # sqrt(gamma) * chol(Sigma)
        self.mu = cp.Parameter(n)
        self.rf = cp.Parameter()
        self.ub = cp.Parameter(n, nonneg=True)
        obj = self.mu @ self.w + self.rf * (1 - cp.sum(self.w)) - 0.5 * cp.sum_squares(self.L.T @ self.w)
        self.prob = cp.Problem(cp.Maximize(obj), [self.w <= self.ub, cp.sum(self.w) <= 1])
        self._cache: dict = {}

    def solve(self, cov: np.ndarray, mu: float, rf: float, gamma: float, ub: np.ndarray, key=None) -> np.ndarray:
        if key is not None and key in self._cache:
            return self._cache[key]
        chol = np.linalg.cholesky(cov + 1e-10 * np.eye(self.n))
        self.L.value = np.sqrt(gamma) * chol
        self.mu.value = np.full(self.n, mu)
        self.rf.value = rf
        self.ub.value = ub
        try:
            self.prob.solve(solver="CLARABEL")
            x = np.clip(np.asarray(self.w.value, dtype=float), 0.0, None)
        except Exception:
            x = np.zeros(self.n)
        x = np.minimum(x, ub)
        if x.sum() > 1:
            x = x / x.sum()
        if key is not None:
            self._cache[key] = x
        return x
