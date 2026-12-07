"""The weekly panel: daily returns of every ticker, the decision dates and each week's universe.

Same file as the main repo (data/processed/panel/panel.npz, from its src/build_panel.py):
  days (D,), tickers (T,), ret/logrange/logdv/valid (D, T), spy_ret/rf (D,), dec_idx (W,), univ (W, N)
univ[w] holds the ticker indices of week w's universe, sorted by 60-day dollar volume (largest first).

Differences from the main repo's common.Panel (on purpose):
  * a portfolio chosen at decision w is held until the next decision date (4 days in holiday weeks, 126 of the
    728 weeks), not a fixed 5 days that would count the day after a holiday week's decision twice;
  * the cash rate a decision may use is the one known at the decision date (rf[t]), not next week's.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

H = 5                                   # longest holding period (trading days)
PANEL = Path("data/processed/panel/panel.npz")


@dataclass
class Panel:
    days: pd.DatetimeIndex
    tickers: np.ndarray
    ret: np.ndarray                     # (D, T) daily simple returns (0 where missing)
    logrange: np.ndarray
    logdv: np.ndarray                   # (D, T) log dollar volume (NaN where missing)
    valid: np.ndarray
    spy_ret: np.ndarray
    rf: np.ndarray                      # (D,) daily cash return, known on that day
    dec_idx: np.ndarray                 # (W,) day index of each decision
    univ: np.ndarray                    # (W, N) ticker indices
    extra: dict = field(default_factory=dict)   # aligned daily arrays (news, earnings), (D, T) each

    @property
    def n_weeks(self) -> int:
        return len(self.dec_idx)

    @property
    def n_stocks(self) -> int:
        return self.univ.shape[1]

    def date(self, w: int) -> pd.Timestamp:
        return self.days[self.dec_idx[w]]

    def hold_len(self, w: int) -> int:
        """Trading days from decision w to the next decision (at most H)."""
        if w + 1 < self.n_weeks:
            return int(min(self.dec_idx[w + 1] - self.dec_idx[w], H))
        return int(min(H, len(self.days) - 1 - self.dec_idx[w]))

    def fwd(self, w: int, pad: bool = False):
        """Daily returns (n, N) of week w's universe while the portfolio is held, and the cash return (n,).
        pad: zero rows up to H (exact for buy-and-hold), for fixed-shape training arrays."""
        t, n = self.dec_idx[w], self.hold_len(w)
        r, rf = self.ret[t + 1:t + 1 + n][:, self.univ[w]], self.rf[t + 1:t + 1 + n]
        if pad and n < H:
            r = np.vstack([r, np.zeros((H - n, r.shape[1]), r.dtype)])
            rf = np.concatenate([rf, np.zeros(H - n, rf.dtype)])
        return r, rf

    def cash_known(self, w: int) -> float:
        """This week's cash return as known at the decision (today's rate times the holding days)."""
        return float(self.rf[self.dec_idx[w]] * self.hold_len(w))

    def weeks_between(self, start, end) -> np.ndarray:
        """Week indices whose holding period lies inside [start, end] (purged at the end)."""
        a, b = pd.Timestamp(start), pd.Timestamp(end)
        out = []
        for w in range(self.n_weeks):
            d = self.date(w)
            if a <= d <= b:
                last = self.dec_idx[w] + self.hold_len(w)
                if last < len(self.days) and self.days[last] <= b:
                    out.append(w)
        return np.array(out, dtype=int)

    def year_weeks(self, year: int, end: str | None = None) -> np.ndarray:
        return self.weeks_between(f"{year}-01-01", end or f"{year}-12-31")

    def trailing(self, w: int, n: int = 252) -> np.ndarray:
        t = self.dec_idx[w]
        return self.ret[t - n + 1:t + 1][:, self.univ[w]]


def load_panel(path: str | Path = PANEL, top_n: int | None = None) -> Panel:
    z = np.load(path, allow_pickle=True)
    P = Panel(pd.to_datetime(z["days"]), z["tickers"].astype(str), z["ret"], z["logrange"], z["logdv"], z["valid"],
              z["spy_ret"], z["rf"], z["dec_idx"], z["univ"])
    if top_n:                                             # univ is sorted by dollar volume, largest first
        P.univ = np.ascontiguousarray(P.univ[:, :top_n])
    return P


def align_columns(arrays: dict[str, np.ndarray], src_tickers, P: Panel, src_days=None) -> dict[str, np.ndarray]:
    """Reindex (D', T') arrays to the panel's (D, T) by ticker name (and date, if src_days is given);
    tickers or days missing from the source get 0."""
    src = pd.Index(np.asarray(src_tickers).astype(str))
    col = src.get_indexer(P.tickers)
    row = None if src_days is None else pd.DatetimeIndex(src_days).get_indexer(P.days)
    out = {}
    for k, a in arrays.items():
        b = np.zeros((len(P.days), len(P.tickers)), np.float32)
        a = a if row is None else np.where((row >= 0)[:, None], a[np.clip(row, 0, None)], 0.0)
        ok = col >= 0
        b[:, ok] = a[:, col[ok]]
        out[k] = b
    return out


def synthetic_panel(n_tickers: int = 60, n_univ: int = 40, start: str = "2008-01-01", end: str = "2023-12-31",
                    seed: int = 0) -> Panel:
    """Fake panel with holidays, a market factor and turnover in the universe (tests and --synthetic)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    hol = rng.choice(len(days), size=len(days) // 60, replace=False)        # about 4 holidays a year
    days = days.delete(np.sort(hol))
    D = len(days)
    mkt = rng.normal(0.0008, 0.01, D)                                 # equity premium well above cash
    beta = rng.uniform(0.5, 1.5, n_tickers)
    vol = rng.uniform(0.008, 0.025, n_tickers)
    ret = (mkt[:, None] * beta + rng.normal(0, 1, (D, n_tickers)) * vol).astype(np.float32)
    logdv = (rng.normal(16, 1, n_tickers) + rng.normal(0, 0.3, (D, n_tickers))).astype(np.float32)
    s = pd.Series(np.arange(D), index=days)
    dec = s.groupby(days.to_period("W-FRI")).last().to_numpy()
    dec = dec[(dec >= 260) & (dec < D - 5)]
    univ = np.stack([np.argsort(-logdv[t])[:n_univ] for t in dec]).astype(np.int32)
    return Panel(days, np.array([f"T{i:03d}" for i in range(n_tickers)]), ret,
                 np.abs(ret).astype(np.float32) * 1.5, logdv, np.ones((D, n_tickers), np.float32),
                 mkt.astype(np.float32), np.full(D, 0.0001, np.float32), dec.astype(np.int64), univ)
