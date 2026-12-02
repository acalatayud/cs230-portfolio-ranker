"""Weekly arrays for the learned portfolio policies (ranker and published baselines) and the goal vector. Inputs use
data up to the decision date only; next week's returns are the training signal, never an input."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import COST, HORIZON, MAX_W
from ..covariance import full_covariance
from ..goals import Goal, is_excluded
from ..model.base_qp import BaseQP
from .features import MARKET_FEATURES, TAB_FEATURES, holding_days, holding_window

STOCK_COLS = [f"{c}_cs" for c in TAB_FEATURES]           # plus ranked log forecast volatility
MARKET_COLS = [f"{c}_z" for c in MARKET_FEATURES]
TRAIN_GAMMAS = (3.0, 9.0, 18.0, 35.0)
MISS_WINDOW, MISS_MIN, MISS_CLIP = 13, 4, 2.0
LOG_TRAIN_GAMMAS = np.log(TRAIN_GAMMAS)


def goal_vector(goal: Goal, drawdown: float = 0.0) -> np.ndarray:
    """[standardized log gamma, loss aversion, excludes anything, loss limit, drawdown / loss limit]."""
    return np.array([(np.log(goal.risk_aversion) - LOG_TRAIN_GAMMAS.mean()) / LOG_TRAIN_GAMMAS.std(),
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
    pv: np.ndarray         # (W,) predicted weekly variance of the base mix
    rv: np.ndarray         # (W,) its realized variance over the next week (known one week later)
    miss: np.ndarray       # (W,) log(realized / predicted) over the previous MISS_WINDOW weeks
    base_ca: np.ndarray    # (W, N) cost-aware base (gamma = 9) along its own drifting holdings
    ca_end: np.ndarray     # (N,) its holdings after the last week (start of the next block)


def drift_holdings(h: np.ndarray, r: np.ndarray, rf: np.ndarray) -> np.ndarray:
    """Stock weights after holding h through daily returns r (H, N) with cash earning rf (H,)."""
    v = h * np.prod(1 + r, axis=0)
    tot = v.sum() + (1 - h.sum()) * np.prod(1 + rf)
    return v / tot


def build_weeks(rows: pd.DataFrame, sigma: np.ndarray, close: pd.DataFrame, rf: pd.Series,
                tickers: list[str], mu_market: float, qp: BaseQP | None = None,
                gammas=TRAIN_GAMMAS, h0: np.ndarray | None = None) -> WeekData:
    """rows: the pipeline's rows for consecutive weeks; sigma: risk forecast aligned with rows;
    h0: holdings of the cost-aware base path at the start (zeros: all cash)."""
    close = close.sort_index().ffill(limit=5)
    rets = close.pct_change()
    rf = rf.reindex(close.index).fillna(0.0)
    pos = pd.Series(np.arange(len(close)), index=close.index)
    hdays = holding_days(close.index)
    qp = qp or BaseQP(len(tickers))
    ca_qp = BaseQP(len(tickers), cost=COST)
    h = np.zeros(len(tickers)) if h0 is None else np.asarray(h0, dtype=float)
    rows = rows.assign(_sigma=sigma)
    out = {k: [] for k in ["z", "m", "valid", "cov", "r", "rf", "base", "mu_excess", "pv", "rv", "base_ca"]}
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
        n = holding_window(hdays, d)                    # held until the next decision date; padded with
        r_week = np.zeros((HORIZON, len(tickers)))      # zero returns (exact for buy-and-hold) to HORIZON rows
        rf_week = np.zeros(HORIZON)
        r_week[:n] = rets.iloc[p + 1:p + 1 + n].reindex(columns=tickers).fillna(0.0).to_numpy()
        rf_week[:n] = rf.iloc[p + 1:p + 1 + n].to_numpy()
        out["r"].append(r_week)
        out["rf"].append(rf_week)
        out["mu_excess"].append(mu_market - cash_ret)
        out["base"].append(np.stack([qp.solve(cov, mu_market, cash_ret, g, ub, key=(d, g)) for g in gammas]))
        x_ca = ca_qp.solve(cov, mu_market, cash_ret, gammas[1], ub, h=h * valid)
        out["base_ca"].append(x_ca)
        h = drift_holdings(x_ca, out["r"][-1], out["rf"][-1])
        mix = base_mix(x_ca, valid)
        out["pv"].append(float(mix @ cov @ mix))
        out["rv"].append(float(((out["r"][-1] @ mix) ** 2).sum()))
    arr = {k: np.stack(v) for k, v in out.items()}
    return WeekData(dates=dates, tickers=tickers, z=arr["z"], m=arr["m"], valid=arr["valid"],
                    cov=arr["cov"].astype(np.float32), r=arr["r"].astype(np.float32),
                    rf=arr["rf"].astype(np.float32), base=arr["base"].astype(np.float32),
                    mu_excess=arr["mu_excess"].astype(np.float32), pv=arr["pv"], rv=arr["rv"],
                    miss=risk_miss(arr["pv"], arr["rv"]), base_ca=arr["base_ca"].astype(np.float32), ca_end=h)


def base_mix(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Stock weights of a base portfolio rescaled to 100% invested (uniform if it holds nothing)."""
    x = x * valid
    return x / x.sum() if x.sum() > 1e-8 else valid / max(valid.sum(), 1)


def risk_miss_value(pv_past, rv_past) -> float:
    """log(realized / predicted variance) of the base mix over past weeks only, clipped."""
    pv_past, rv_past = np.asarray(pv_past)[-MISS_WINDOW:], np.asarray(rv_past)[-MISS_WINDOW:]
    if len(pv_past) < MISS_MIN or pv_past.sum() <= 0:
        return 0.0
    return float(np.clip(np.log(max(rv_past.sum(), 1e-12) / pv_past.sum()), -MISS_CLIP, MISS_CLIP))


def risk_miss(pv: np.ndarray, rv: np.ndarray) -> np.ndarray:
    """Risk-miss signal for each week from weeks t-2 and earlier (week t-1's realized variance can
    end after decision t in holiday weeks, so it is skipped)."""
    return np.array([risk_miss_value(pv[:max(t - 1, 0)], rv[:max(t - 1, 0)]) for t in range(len(pv))],
                    dtype=np.float32)


def attach_risk_miss(*weeks: WeekData) -> None:
    """Recompute the signal over consecutive WeekData blocks, so a block starts with the previous one's history."""
    pv = np.concatenate([w.pv for w in weeks])
    rv = np.concatenate([w.rv for w in weeks])
    miss, i = risk_miss(pv, rv), 0
    for w in weeks:
        w.miss = miss[i:i + len(w.pv)]
        i += len(w.pv)


def slice_weeks(w: WeekData, start=None, end=None) -> WeekData:
    """The weeks of w with start <= date <= end (either bound optional)."""
    lo = pd.Timestamp(start) if start is not None else pd.Timestamp.min
    hi = pd.Timestamp(end) if end is not None else pd.Timestamp.max
    keep = np.array([lo <= pd.Timestamp(d) <= hi for d in w.dates])
    fields = {k: (v[keep] if isinstance(v, np.ndarray) and k != "ca_end" else v) for k, v in w.__dict__.items()}
    fields["dates"] = [d for d, k in zip(w.dates, keep, strict=True) if k]
    return WeekData(**fields)


def concat_weeks(*weeks: WeekData) -> WeekData:
    """Consecutive WeekData blocks as one (same tickers)."""
    fields = {k: np.concatenate([getattr(w, k) for w in weeks]) for k, v in weeks[0].__dict__.items()
              if isinstance(v, np.ndarray) and k != "ca_end"}
    return WeekData(dates=[d for w in weeks for d in w.dates], tickers=weeks[0].tickers,
                    ca_end=weeks[-1].ca_end, **fields)


def excluded_mask(goal: Goal, tickers: list[str]) -> np.ndarray:
    return np.array([is_excluded(t, goal) for t in tickers])
