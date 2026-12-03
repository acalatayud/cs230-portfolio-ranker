"""The differentiable investor score used as the training objective (CS230: the loss function).

    U = sum_d R_d - gamma/2 sum_d R_d^2 - kappa sum_d max(-R_d, 0) - cost * turnover
It matches evaluation.backtest.utility, so training and evaluation optimize the same quantity.
"""
from __future__ import annotations

import torch


def week_utility(w, h, r, rf, gamma, kappa, cost: float):
    """w, h (B,N) target and current weights; r (B,H,N) daily simple returns; rf (B,H); gamma, kappa (B,).
    Returns U (B,), end-of-week weights (B,N), weekly net return (B,), turnover (B,)."""
    v = w[:, None, :] * torch.cumprod(1 + r, dim=1)
    cash = (1 - w.sum(1))[:, None] * torch.cumprod(1 + rf, dim=1)
    tot = v.sum(2) + cash
    R = tot / torch.cat([torch.ones_like(tot[:, :1]), tot[:, :-1]], dim=1) - 1
    turnover = (w - h).abs().sum(1)
    tc = cost * turnover
    U = R.sum(1) - gamma / 2 * (R ** 2).sum(1) - kappa * torch.relu(-R).sum(1) - tc
    return U, v[:, -1] / tot[:, -1:], torch.prod(1 + R, dim=1) - 1 - tc, turnover
