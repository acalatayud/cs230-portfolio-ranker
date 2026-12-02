"""Earnings events from SEC EDGAR, point in time, for the panel's tickers.

  announcements.csv  ticker, cik, accepted (UTC), day: the trading day the market first reacts to an earnings
                     release (8-K with item 2.02). Accepted at or after 16:00 New York time -> the next day.
  sue.csv            ticker, cik, period_end, eps, filed, sue: diluted EPS per fiscal quarter as first reported
                     in a 10-Q / 10-K (Q4 = annual minus the first three quarters), and the standardized unexpected
                     earnings SUE = (EPS_q - EPS_{q-4}) / std of the previous 8 such changes (at least 4). Usable
                     from the first trading day after `filed` (panel/features.py).

  industry.csv       ticker, cik, sic: the company's current 4-digit SIC code (the return forecaster's targets are
                     industry-neutral, panel/forecast.py).

Inputs: data/raw/edgar/submissions.zip (filing index, incl. the -submissions-NNN.json overflow files),
data/raw/edgar/companyfacts.zip (XBRL facts; optional, SUE is skipped without it) and the ticker -> CIK map
data/processed/edgar/ticker_map.parquet (main repo src/build_edgar_map.py; needs pyarrow).
Current tickers only (EDGAR's map), so delisted companies are missing: the panel is survivor-biased anyway.

  python -m portfolio_ranker.panel.earnings              # --root defaults to the main repo (holds data/)
"""
from __future__ import annotations

import argparse
import json
import logging
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO_ROOT

log = logging.getLogger(__name__)
EPS_TAGS = ("EarningsPerShareDiluted", "EarningsPerShareBasic")
FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT"}


def effective_day(accepted_utc: pd.Series) -> pd.Series:
    """Calendar date of the first market reaction: New York date, +1 day if accepted at/after 16:00."""
    ny = pd.to_datetime(accepted_utc, utc=True, errors="coerce").dt.tz_convert("America/New_York")
    day = ny.dt.tz_localize(None).dt.normalize()
    return day + pd.to_timedelta((ny.dt.hour >= 16).astype(int), unit="D")


def _columns(d: dict) -> pd.DataFrame:
    keys = ["form", "items", "acceptanceDateTime", "filingDate"]
    return pd.DataFrame({k: d.get(k, []) for k in keys})


def announcements(sub_zip: Path, ciks: dict[str, list[str]]) -> pd.DataFrame:
    """8-K item 2.02 filings of the given CIKs (cik -> tickers)."""
    rows = []
    with zipfile.ZipFile(sub_zip) as z:
        names = set(z.namelist())
        for n, (cik, tickers) in enumerate(ciks.items()):
            main = f"CIK{cik}.json"
            if main not in names:
                continue
            d = json.loads(z.read(main))
            parts = [_columns(d["filings"]["recent"])]
            for f in d["filings"].get("files", []):
                if f["name"] in names:
                    parts.append(_columns(json.loads(z.read(f["name"]))))
            f = pd.concat(parts, ignore_index=True)
            f = f[f["form"].isin(["8-K", "8-K/A"]) & f["items"].astype(str).str.contains("2.02", regex=False)]
            for t in tickers:
                rows.append(pd.DataFrame({"ticker": t, "cik": cik, "accepted": f["acceptanceDateTime"].to_numpy()}))
            if n % 500 == 0:
                log.info("[earnings] announcements: %d / %d companies", n, len(ciks))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["ticker", "cik", "accepted"])
    out["day"] = effective_day(out["accepted"])
    return out.dropna(subset=["day"]).drop_duplicates(["ticker", "day"]).sort_values(["ticker", "day"])


def quarterly_eps(units: list[dict]) -> pd.DataFrame:
    """Fiscal-quarter EPS as first reported: (period_end, eps, filed)."""
    f = pd.DataFrame(units)
    if f.empty or not {"start", "end", "val", "filed", "form"} <= set(f.columns):
        return pd.DataFrame(columns=["period_end", "eps", "filed"])
    f = f[f["form"].isin(FORMS)].copy()
    for c in ("start", "end", "filed"):
        f[c] = pd.to_datetime(f[c], errors="coerce")
    f = f.dropna(subset=["start", "end", "filed", "val"])
    f["days"] = (f["end"] - f["start"]).dt.days
    first = f.sort_values("filed").drop_duplicates(["start", "end"], keep="first")   # first report, not restated
    q = first[(first["days"] >= 75) & (first["days"] <= 105)][["start", "end", "val", "filed"]]
    a = first[(first["days"] >= 350) & (first["days"] <= 380)]
    q4 = []
    for _, y in a.iterrows():                       # Q4 = annual - three quarters inside the fiscal year
        inside = q[(q["start"] >= y["start"] - pd.Timedelta(days=5)) & (q["end"] <= y["end"] + pd.Timedelta(days=5))]
        if (abs((inside["end"] - y["end"]).dt.days) <= 5).any() or len(inside) != 3:
            continue
        q4.append({"start": inside["end"].max() + pd.Timedelta(days=1), "end": y["end"],
                   "val": y["val"] - inside["val"].sum(), "filed": max(y["filed"], inside["filed"].max())})
    q = pd.concat([q, pd.DataFrame(q4)], ignore_index=True) if q4 else q
    q = q.sort_values("end").drop_duplicates("end", keep="first")
    return q.rename(columns={"end": "period_end", "val": "eps"})[["period_end", "eps", "filed"]]


def sue_table(q: pd.DataFrame, history: int = 8, min_history: int = 4) -> pd.DataFrame:
    """SUE of each quarter from the same quarter a year earlier (seasonal random walk)."""
    q = q.sort_values("period_end").reset_index(drop=True)
    ends = q["period_end"].to_numpy()
    diffs = np.full(len(q), np.nan)
    for i, e in enumerate(ends):
        lag = np.abs((ends - (e - np.timedelta64(365, "D"))) / np.timedelta64(1, "D"))
        j = np.where((lag <= 20) & (np.arange(len(q)) < i))[0]
        if len(j):
            diffs[i] = q["eps"].iloc[i] - q["eps"].iloc[j[-1]]
    sue = np.full(len(q), np.nan)
    for i in range(len(q)):
        past = diffs[max(0, i - history):i]
        past = past[np.isfinite(past)]
        if np.isfinite(diffs[i]) and len(past) >= min_history:
            sue[i] = diffs[i] / max(past.std(), 0.01)
    return q.assign(sue=sue)


def sue_events(facts_zip: Path, ciks: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(facts_zip) as z:
        names = set(z.namelist())
        for n, (cik, tickers) in enumerate(ciks.items()):
            name = f"CIK{cik}.json"
            if name not in names:
                continue
            facts = json.loads(z.read(name)).get("facts", {}).get("us-gaap", {})
            tag = next((t for t in EPS_TAGS if t in facts), None)
            if tag is None:
                continue
            units = facts[tag].get("units", {}).get("USD/shares", [])
            s = sue_table(quarterly_eps(units))
            for t in tickers:
                rows.append(s.assign(ticker=t, cik=cik))
            if n % 500 == 0:
                log.info("[earnings] SUE: %d / %d companies", n, len(ciks))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["period_end", "eps", "filed", "sue", "ticker", "cik"])


def industries(sub_zip: Path, ciks: dict[str, list[str]]) -> pd.DataFrame:
    """ticker, cik, sic (4-digit Standard Industrial Classification code from the company's EDGAR record)."""
    rows = []
    with zipfile.ZipFile(sub_zip) as z:
        names = set(z.namelist())
        for cik, tickers in ciks.items():
            if f"CIK{cik}.json" not in names:
                continue
            sic = str(json.loads(z.read(f"CIK{cik}.json")).get("sic") or "")
            if sic.isdigit():
                rows += [dict(ticker=t, cik=cik, sic=int(sic)) for t in tickers]
    return pd.DataFrame(rows, columns=["ticker", "cik", "sic"])


def panel_ciks(ticker_map: Path, tickers) -> dict[str, list[str]]:
    m = pd.read_parquet(ticker_map)
    m = m[m["ticker"].isin(set(map(str, tickers)))]
    out: dict[str, list[str]] = {}
    for t, c in zip(m["ticker"], m["cik"], strict=True):
        out.setdefault(str(c).zfill(10), []).append(t)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="main repo root (holds data/raw, data/processed)")
    ap.add_argument("--panel", type=Path, default=None, help="panel whose tickers to cover (default: panel_1000)")
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/data/processed/earnings")
    ap.add_argument("--industry-only", action="store_true", help="only write industry.csv (a few minutes)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = a.root
    panel = a.panel or (root / "data/processed/panel/panel_1000.npz")
    out = a.out or (root / "data/processed/earnings")
    out.mkdir(parents=True, exist_ok=True)
    tickers = np.load(panel, allow_pickle=True)["tickers"]
    ciks = panel_ciks(root / "data/processed/edgar/ticker_map.parquet", tickers)
    log.info("[earnings] %d panel tickers -> %d companies", len(tickers), len(ciks))
    ind = industries(root / "data/raw/edgar/submissions.zip", ciks)
    ind.to_csv(out / "industry.csv", index=False)
    log.info("[earnings] industry codes for %d tickers (%d two-digit industries) -> %s", ind["ticker"].nunique(),
             (ind["sic"] // 100).nunique(), out / "industry.csv")
    if a.industry_only:
        return
    ann = announcements(root / "data/raw/edgar/submissions.zip", ciks)
    ann.to_csv(out / "announcements.csv", index=False)
    log.info("[earnings] %d announcements for %d tickers -> %s", len(ann), ann["ticker"].nunique(), out)
    facts = root / "data/raw/edgar/companyfacts.zip"
    if facts.exists():
        s = sue_events(facts, ciks)
        s.to_csv(out / "sue.csv", index=False)
        log.info("[earnings] %d quarters with SUE for %d tickers", int(s["sue"].notna().sum()), s["ticker"].nunique())
    else:
        log.warning("[earnings] %s not found: SUE skipped (announcement features only)", facts)


if __name__ == "__main__":
    main()
