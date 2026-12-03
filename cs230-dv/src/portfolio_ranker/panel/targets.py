"""Forecast targets on the panel: next week's realized variance and the residual-return labels.

  risk    realized variance = sum of squared daily log returns until the next decision, scaled to H days
  return  two labels: the residual return until the next decision (about 1 week) and over the next LONG trading
          days. Residual = log return minus beta x SPY's, divided by the stock's 60-day volatility, minus the mean
          of its industry (2-digit SIC, industries with 5+ stocks; else the universe mean), z-scored and clipped
          to +-4. Each label records the day its window ends, so training can drop labels that reach into a
          later block (panel/forecast.py).
"""
from __future__ import annotations

import numpy as np

from .data import H, Panel

LONG = 20                # trading days of the second return target


def targets(P: Panel, w: int):
    """(N,) realized variance scaled to H days and (N,) demeaned log return over week w's holding period."""
    r, _ = P.fwd(w)
    lr = np.log1p(np.clip(r, -0.95, None))
    n = max(len(r), 1)
    rv = (lr ** 2).sum(0) * H / n
    ret = lr.sum(0)
    return rv.astype(np.float32), np.clip(ret - ret.mean(), -0.3, 0.3).astype(np.float32)


def _neutralize(y: np.ndarray, groups: np.ndarray | None, min_size: int = 5) -> np.ndarray:
    """y minus its industry mean (industries with at least min_size stocks; the others: the universe mean)."""
    out = y - y.mean()
    if groups is None:
        return out
    for g in np.unique(groups[groups >= 0]):
        m = groups == g
        if m.sum() >= min_size:
            out[m] = y[m] - y[m].mean()
    return out


def return_targets(P: Panel, w: int):
    """(2, N) residual-return targets of week w (holding period; next LONG days) and (2,) the day index where each
    label's window ends (-1: the window runs past the panel, target NaN)."""
    t, idx = int(P.dec_idx[w]), P.univ[w]
    r60, spy60 = P.ret[t - 59:t + 1][:, idx], P.spy_ret[t - 59:t + 1]
    beta = ((r60 - r60.mean(0)) * (spy60 - spy60.mean())[:, None]).mean(0) / (spy60.var() + 1e-12)
    vol = np.maximum(r60.std(0), 1e-3)
    sic = P.extra.get("sic2")
    groups = None if sic is None else sic[idx]
    out, ends = np.full((2, len(idx)), np.nan, np.float32), np.full(2, -1, np.int64)
    for k, n in enumerate((P.hold_len(w), LONG)):
        if n < 1 or t + n > len(P.days) - 1:
            continue
        lr = np.log1p(np.clip(P.ret[t + 1:t + 1 + n][:, idx], -0.95, None)).sum(0)
        spy = np.log1p(P.spy_ret[t + 1:t + 1 + n]).sum()
        y = _neutralize((lr - beta * spy) / (vol * np.sqrt(n)), groups)
        out[k] = np.clip(y / (y.std() + 1e-8), -4, 4)
        ends[k] = t + n
    return out, ends
