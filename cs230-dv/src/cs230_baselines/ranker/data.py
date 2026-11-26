"""Weekly arrays for ranker training and the goal vector. Inputs use data up to the decision
date only; next week's returns are the training signal, never an input."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import HORIZON, MAX_W
from ..covariance import full_covariance
from ..features import MARKET_FEATURES, TAB_FEATURES
from ..goals import Goal, is_excluded
from .base import BaseQP

STOCK_COLS = [f"{c}_cs" for c in TAB_FEATURES]           # plus ranked log forecast volatility
MARKET_COLS = [f"{c}_z" for c in MARKET_FEATURES]
TRAIN_GAMMAS = (3.0, 9.0, 18.0, 35.0)
_LOG_G = np.log(TRAIN_GAMMAS)


def goal_vector(goal: Goal, drawdown: float = 0.0) -> np.ndarray:
    """[standardized log gamma, loss aversion, excludes anything, loss limit, drawdown / loss limit]."""
    return np.array([(np.log(goal.risk_aversion) - _LOG_G.mean()) / _LOG_G.std(),
                     goal.loss_aversion * 5.0,
                     float(bool(goal.excluded)),
                     goal.max_drawdown * 4.0,
                     min(drawdown / goal.max_drawdown, 2.0)], dtype=np.float32)


def stock_inputs(pred: pd.DataFrame, tickers: list[str], sigma: pd.Series):
    """(N, F) features, (N,) valid mask, (N,) sigma for one week."""
    p = pred.reindex(tickers)
    valid = p[STOCK_COLS[0]].notna().to_numpy() & sigma.reindex(tickers).notna().to_numpy()
    lsig = np.log(sigma.reindex(tickers).to_numpy(float))
    lsig_cs = np.zeros(len(tickers))
    if valid.sum() > 1:
        v = lsig[valid]
        lsig_cs[valid] = (v - v.mean()) / (v.std() + 1e-8)
    z = np.column_stack([p[STOCK_COLS].fillna(0.0).to_numpy(float), lsig_cs])
    z[~valid] = 0.0
    return z.astype(np.float32), valid, sigma.reindex(tickers).fillna(sigma.median()).to_numpy(float)


@dataclass
class WeekData:
    dates: list
    tickers: list[str]
    z: np.ndarray          # (W, N, F)
    m: np.ndarray          # (W, M)
    valid: np.ndarray      # (W, N)
    cov: np.ndarray        # (W, N, N)
    r: np.ndarray          # (W, H, N) next week's daily returns
    rf: np.ndarray         # (W, H)
    base: np.ndarray       # (W, G, N) per training gamma
    mu_excess: np.ndarray  # (W,)


def build_weeks(rows: pd.DataFrame, sigma: np.ndarray, close: pd.DataFrame, rf: pd.Series,
                tickers: list[str], mu_market: float, qp: BaseQP | None = None,
                gammas=TRAIN_GAMMAS) -> WeekData:
    """rows: the pipeline's rows for consecutive weeks; sigma: risk forecast aligned with rows."""
    close = close.sort_index().ffill(limit=5)
    rets = close.pct_change()
    rf = rf.reindex(close.index).fillna(0.0)
    pos = pd.Series(np.arange(len(close)), index=close.index)
    qp = qp or BaseQP(len(tickers))
    rows = rows.assign(_sigma=sigma)
    out = {k: [] for k in ["z", "m", "valid", "cov", "r", "rf", "base", "mu_excess"]}
    dates = sorted(rows["date"].unique())
    for d in dates:
        pred = rows[rows["date"] == d].set_index("ticker")
        sig = pred["_sigma"]
        z, valid, sig_arr = stock_inputs(pred, tickers, sig)
        cov = full_covariance(close.loc[:d], pd.Series(sig_arr, index=tickers), tickers)
        p = pos[d]
        cash_ret = float(pred["cash_ret"].iloc[0])
        ub = MAX_W * valid.astype(float)
        out["z"].append(z)
        out["m"].append(pred[MARKET_COLS].iloc[0].to_numpy(np.float32))
        out["valid"].append(valid)
        out["cov"].append(cov)
        out["r"].append(rets.iloc[p + 1:p + 1 + HORIZON].reindex(columns=tickers).fillna(0.0).to_numpy())
        out["rf"].append(rf.iloc[p + 1:p + 1 + HORIZON].to_numpy())
        out["mu_excess"].append(mu_market - cash_ret)
        out["base"].append(np.stack([qp.solve(cov, mu_market, cash_ret, g, ub, key=(d, g)) for g in gammas]))
    arr = {k: np.stack(v) for k, v in out.items()}
    return WeekData(dates=dates, tickers=tickers, z=arr["z"], m=arr["m"], valid=arr["valid"],
                    cov=arr["cov"].astype(np.float32), r=arr["r"].astype(np.float32),
                    rf=arr["rf"].astype(np.float32), base=arr["base"].astype(np.float32),
                    mu_excess=arr["mu_excess"].astype(np.float32))


def excluded_mask(goal: Goal, tickers: list[str]) -> np.ndarray:
    return np.array([is_excluded(t, goal) for t in tickers])
