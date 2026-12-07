"""Order-preserving loss-limit controller (guarantee C2 without breaking C1).

Adaptive-conformal update per investor, theta <- min(0, theta + eta (alpha - breach)), and caps exp(theta)
taken in order of caution, so a more cautious investor's cap is never above a less cautious one's.
"""
from __future__ import annotations

import numpy as np

from ..goals import Goal, more_cautious


class LossLimitController:
    """Order-preserving adaptive-conformal exposure caps (C2, keeps C1)."""

    def __init__(self, goals: list[Goal], eta: float):
        self.eta = eta
        self.order = sorted(goals, key=lambda g: (g.risk_aversion, g.loss_aversion, -g.weekly_loss_limit,
                                                  -g.breach_rate, g.name))
        self.theta = {g.name: 0.0 for g in goals}

    def caps(self) -> dict[str, float]:
        m = {}
        for i, g in enumerate(self.order):
            looser = [m[b.name] for b in self.order[:i] if more_cautious(g, b)]
            m[g.name] = min([float(np.exp(self.theta[g.name]))] + looser)
        return m

    def update(self, goal: Goal, weekly_return: float) -> None:
        breach = float(weekly_return < -goal.weekly_loss_limit)
        self.theta[goal.name] = min(0.0, self.theta[goal.name] + self.eta * (goal.breach_rate - breach))
