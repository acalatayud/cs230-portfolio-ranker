"""Point-in-time features on the panel. Everything at decision w uses data up to the decision day's close.

Stock features (z-scored across the week's universe, clipped to +-4):
  price     vol20, vol60, mom5, mom20, mom60, mom12_1, beta60, max20, log dollar volume (main repo ranker.py)
  news      FinBERT: 5-day count-weighted sentiment, sentiment surprise (5-day minus 60-day), abnormal news
            volume (log 5-day count minus log of the 60-day average), has news in 5 days
  earnings  latest earnings-announcement return (stock minus SPY over the 3 days around the 8-K item 2.02, usable
            the day after), days since it, latest standardized unexpected earnings (SUE, usable after the 10-Q /
            10-K filing), expected announcement in the coming week (one year after last year's announcement)
Market features (z-scored with statistics of earlier years only):
  SPY 20-day volatility and return, average 60-day stock volatility; universe news sentiment and abnormal news
  volume; share of the universe expected to announce earnings in the coming week.

News arrays (main repo data/processed/panel/news.npz: sent, lcount, has, aligned to the panel's days/tickers)
assign news dated D to the first trading day after D, so day t holds news published before t.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import Panel, align_columns

PRICE = ["vol20", "vol60", "mom5", "mom20", "mom60", "mom12_1", "beta60", "max20", "dollar_volume"]
NEWS = ["news_sent5", "news_surprise", "news_abnormal", "news_has5"]
EARN = ["earn_ear", "earn_age", "earn_sue", "earn_next_week"]
MARKET_PRICE = ["spy_vol20", "spy_mom20", "avg_vol60"]
MARKET_NEWS = ["mkt_news_sent5", "mkt_news_abnormal"]
MARKET_EARN = ["mkt_earn_share"]
EAR_DAYS, SUE_DAYS, YEAR_DAYS = 60, 95, 252


def _zscore(f: np.ndarray) -> np.ndarray:
    f = (f - f.mean(0)) / (f.std(0) + 1e-8)
    return np.clip(f, -4, 4)


def price_features(P: Panel, w: int) -> np.ndarray:
    t, idx = P.dec_idx[w], P.univ[w]
    r = P.ret[t - 251:t + 1][:, idx]
    spy = P.spy_ret[t - 59:t + 1]
    lg = np.log1p(r)
    r60, r20 = r[-60:], r[-20:]
    beta = ((r60 - r60.mean(0)) * (spy - spy.mean())[:, None]).mean(0) / (spy.var() + 1e-12)
    with np.errstate(all="ignore"):
        dv = np.nanmedian(P.logdv[t - 59:t + 1][:, idx], 0)
    dv = np.nan_to_num(dv, nan=np.nanmedian(dv) if np.isfinite(dv).any() else 0.0)
    f = np.stack([r20.std(0), r60.std(0), lg[-5:].sum(0), lg[-20:].sum(0), lg[-60:].sum(0), lg[:-21].sum(0),
                  beta, r20.max(0), dv], 1)
    return _zscore(f).astype(np.float32)


def market_price_features(P: Panel, w: int) -> np.ndarray:
    t, idx = P.dec_idx[w], P.univ[w]
    spy = P.spy_ret[t - 19:t + 1]
    return np.array([spy.std() * np.sqrt(252), np.log1p(spy).sum(), P.ret[t - 59:t + 1][:, idx].std(0).mean()],
                    np.float32)


# ---------------------------------------------------------------- news

def load_news(P: Panel, path: str | Path, tickers_path: str | Path | None = None) -> None:
    """Attach news arrays to P.extra. news.npz from the main repo is aligned to panel.npz's tickers; if it has a
    'tickers' (and 'days') key, it is aligned by name instead."""
    z = np.load(path, allow_pickle=True)
    arrays = {k: z[k] for k in ("sent", "lcount", "has")}
    src_t = z["tickers"] if "tickers" in z else (np.load(tickers_path, allow_pickle=True)["tickers"]
                                                 if tickers_path else P.tickers)
    src_d = pd.to_datetime(z["days"]) if "days" in z else None
    if src_d is None and arrays["sent"].shape[0] != len(P.days):
        raise ValueError("news.npz has no 'days' and a different number of days than the panel")
    P.extra.update({f"news_{k}": v for k, v in align_columns(arrays, src_t, P, src_d).items()})


def _window_sum(a: np.ndarray, t: int, n: int, idx) -> np.ndarray:
    return a[max(t - n + 1, 0):t + 1][:, idx].sum(0)


def news_features(P: Panel, w: int):
    """(N, 4) stock features and (2,) market features at week w."""
    t, idx = P.dec_idx[w], P.univ[w]
    cnt = np.expm1(P.extra["news_lcount"])
    s = P.extra["news_sent"] * cnt
    c5, c60 = _window_sum(cnt, t, 5, idx), _window_sum(cnt, t, 60, idx)
    s5, s60 = _window_sum(s, t, 5, idx), _window_sum(s, t, 60, idx)
    sent5 = np.where(c5 > 0, s5 / np.maximum(c5, 1e-9), 0.0)
    sent60 = np.where(c60 > 0, s60 / np.maximum(c60, 1e-9), 0.0)
    surprise = np.where(c5 > 0, sent5 - sent60, 0.0)
    abnormal = np.log1p(c5) - np.log1p(c60 / 12)
    stock = np.stack([_zscore(sent5), _zscore(surprise), _zscore(abnormal), (c5 > 0).astype(float)], 1)
    mkt = np.array([s5.sum() / max(c5.sum(), 1e-9), np.log1p(c5.sum()) - np.log1p(c60.sum() / 12)])
    return stock.astype(np.float32), mkt.astype(np.float32)


# ---------------------------------------------------------------- earnings

def load_earnings(P: Panel, events_dir: str | Path) -> None:
    """Daily earnings arrays from the event tables written by panel/earnings.py (announcements.csv, sue.csv).
    ear: announcement return placed on the day it becomes known (the day after the announcement day);
    ann: 1 on announcement days; sue: SUE placed on the first trading day after the filing date."""
    events_dir = Path(events_dir)
    D, T = len(P.days), len(P.tickers)
    col = pd.Series(np.arange(T), index=P.tickers)
    ann = np.zeros((D, T), np.float32)
    ear = np.full((D, T), np.nan, np.float32)
    sue = np.full((D, T), np.nan, np.float32)
    a = pd.read_csv(events_dir / "announcements.csv", parse_dates=["day"])
    a = a[a["ticker"].isin(col.index)]
    k = P.days.searchsorted(a["day"].to_numpy())                  # first trading day on/after the effective day
    j = col[a["ticker"]].to_numpy()
    ok = k < D - 1
    k, j = k[ok], j[ok]
    ann[k, j] = 1.0
    excess = P.ret - P.spy_ret[:, None]
    lo = np.clip(k - 1, 0, None)
    window = excess[lo, j] + excess[k, j] + excess[k + 1, j]      # days k-1, k, k+1
    ear[k + 1, j] = window                                        # known at the close of day k+1
    if (events_dir / "sue.csv").exists():
        s = pd.read_csv(events_dir / "sue.csv", parse_dates=["filed"])
        s = s[s["ticker"].isin(col.index) & np.isfinite(s["sue"])]
        k2 = P.days.searchsorted(s["filed"].to_numpy(), side="right")   # strictly after the filing date
        j2 = col[s["ticker"]].to_numpy()
        ok = k2 < D
        sue[k2[ok], j2[ok]] = np.clip(s["sue"].to_numpy()[ok], -10, 10)
    ear_ff, ear_age = _ffill_age(ear)
    sue_ff, sue_age = _ffill_age(sue)
    P.extra.update(earn_ann=ann, earn_ear=np.where(ear_age <= EAR_DAYS, ear_ff, 0.0).astype(np.float32),
                   earn_age=np.minimum(ear_age, EAR_DAYS).astype(np.float32) / EAR_DAYS,
                   earn_sue=np.where(sue_age <= SUE_DAYS, sue_ff, 0.0).astype(np.float32))


def _ffill_age(a: np.ndarray):
    """Forward-fill NaN-gapped daily values; also the age in trading days of the value carried (large if none)."""
    out = np.zeros_like(a)
    age = np.full(a.shape, 10_000, np.int32)
    last = np.zeros(a.shape[1], a.dtype)
    last_day = np.full(a.shape[1], -10_000)
    for d in range(a.shape[0]):
        new = np.isfinite(a[d])
        last = np.where(new, a[d], last)
        last_day = np.where(new, d, last_day)
        out[d] = last
        age[d] = np.minimum(d - last_day, 10_000)
    return out, age


def earnings_features(P: Panel, w: int):
    """(N, 4) stock features and (1,) market feature at week w."""
    t, idx = P.dec_idx[w], P.univ[w]
    n = P.hold_len(w)
    a = P.extra["earn_ann"]
    lo, hi = t + 1 - YEAR_DAYS - 3, t + n - YEAR_DAYS + 3           # last year's announcements, +-3 days
    nxt = a[max(lo, 0):max(hi + 1, 0)][:, idx].max(0) if hi >= 0 else np.zeros(len(idx))
    stock = np.stack([_zscore(P.extra["earn_ear"][t, idx]), P.extra["earn_age"][t, idx],
                      _zscore(P.extra["earn_sue"][t, idx]), nxt], 1)
    return stock.astype(np.float32), np.array([nxt.mean()], np.float32)


# ---------------------------------------------------------------- forecasts

def load_industry(P: Panel, path: str | Path) -> float:
    """P.extra["sic2"]: (T,) 2-digit SIC industry of each ticker (-1 unknown), from panel/earnings.py's
    industry.csv. EDGAR gives the current code, not its history. Returns the share of universe slots covered."""
    t = pd.read_csv(path).dropna(subset=["sic"]).drop_duplicates("ticker").set_index("ticker")["sic"]
    sic = pd.Series(P.tickers).map(t).fillna(-100).to_numpy()
    P.extra["sic2"] = (sic // 100).astype(np.int64)
    return float((P.extra["sic2"][P.univ] >= 0).mean())


def load_forecasts(P: Panel, path: str | Path, prefix: str) -> None:
    """Deep forecast file from panel/forecast.py: dates (W',), tickers (T',), sigma / alpha (W', T') with NaN
    where not forecast. Stored in P.extra as (W, T) arrays aligned to the panel's decision weeks."""
    z = np.load(path, allow_pickle=True)
    dates = pd.to_datetime(z["dates"])
    rows = pd.DatetimeIndex(dates).get_indexer(P.days[P.dec_idx])
    cols = pd.Index(z["tickers"].astype(str)).get_indexer(P.tickers)
    for key in ("sigma", "alpha"):
        if key not in z:
            continue
        a = np.full((P.n_weeks, len(P.tickers)), np.nan, np.float32)
        ok_r, ok_c = rows >= 0, cols >= 0
        a[np.ix_(ok_r, ok_c)] = z[key][np.ix_(rows[ok_r], cols[ok_c])]
        P.extra[f"{prefix}_{key}"] = a


# ---------------------------------------------------------------- all features of a week

def stock_columns(use_news: bool, use_earnings: bool, use_alpha: bool) -> list[str]:
    return PRICE + (NEWS if use_news else []) + (EARN if use_earnings else []) + (["alpha_hat"] if use_alpha else [])


def market_columns(use_news: bool, use_earnings: bool) -> list[str]:
    return MARKET_PRICE + (MARKET_NEWS if use_news else []) + (MARKET_EARN if use_earnings else [])


def week_features(P: Panel, w: int, use_news: bool, use_earnings: bool, alpha_key: str | None = None):
    """Raw (N, F) stock features and (M,) unstandardized market features of week w."""
    z, m = [price_features(P, w)], [market_price_features(P, w)]
    if use_news:
        zs, ms = news_features(P, w)
        z.append(zs)
        m.append(ms)
    if use_earnings:
        zs, ms = earnings_features(P, w)
        z.append(zs)
        m.append(ms)
    if alpha_key:
        a = P.extra[alpha_key][w, P.univ[w]]
        a = np.where(np.isfinite(a), a, np.nanmean(a) if np.isfinite(a).any() else 0.0)
        z.append(_zscore(a)[:, None].astype(np.float32))
    return np.concatenate(z, 1).astype(np.float32), np.concatenate(m).astype(np.float32)


def standardize_by_year(P: Panel, raw: np.ndarray, weeks: np.ndarray, min_weeks: int = 52) -> np.ndarray:
    """Z-score each week's market features with the mean / std of all earlier years' weeks (the first year uses
    its own first min_weeks weeks, so it is only ever a training input)."""
    years = np.array([P.date(w).year for w in weeks])
    out = np.zeros_like(raw)
    for y in np.unique(years):
        past = raw[years < y]
        if len(past) < min_weeks:
            past = raw[:min_weeks]
        out[years == y] = (raw[years == y] - past.mean(0)) / (past.std(0) + 1e-8)
    return np.clip(out, -5, 5).astype(np.float32)
