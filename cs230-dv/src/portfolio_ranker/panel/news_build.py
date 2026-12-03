"""FinBERT news features for the panel on any machine (CUDA, Apple MPS or CPU), resumable.

Same definitions as the main repo (src/build_news.py + src/finbert_news.py), which needs an NVIDIA GPU:
  1. stream FNSPID's nasdaq_exteral_data.csv (22 GB) and keep headlines of the panel's tickers, deduplicated on
     (ticker, date, title)                                  -> data/processed/news/headlines_panel.parquet
  2. score each unique title with FinBERT (ProsusAI/finbert): p_pos, p_neg; saved in parts of 100k titles, so an
     interrupted run resumes where it stopped               -> data/processed/news/scores/part_*.parquet
  3. per (day, ticker): mean of p_pos - p_neg, log(1 + count), has news, with news dated D assigned to the first
     trading day strictly after D (no look-ahead)          -> data/processed/panel/news.npz (+ days, tickers)

  python -m portfolio_ranker.panel.news_build             # --root defaults to the main repo (holds data/)
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import REPO_ROOT

log = logging.getLogger(__name__)
PART = 100_000


def extract(csv: Path, tickers: set[str], out: Path, chunk: int = 500_000) -> pd.DataFrame:
    if out.exists():
        return pd.read_parquet(out)
    parts, n = [], 0
    for c in pd.read_csv(csv, usecols=["Date", "Article_title", "Stock_symbol"], dtype=str, chunksize=chunk):
        n += len(c)
        c = c.dropna()
        t = c["Stock_symbol"].str.strip().str.upper()
        keep = t.isin(tickers).to_numpy()
        parts.append(pd.DataFrame({"ticker": t[keep], "date": pd.to_datetime(c["Date"].str[:10][keep], errors="coerce"),
                                   "title": c["Article_title"][keep].str.strip()}))
        if (n // chunk) % 10 == 0:
            log.info("[news] read %s rows, kept %s", f"{n:,}", f"{sum(len(p) for p in parts):,}")
    df = pd.concat(parts, ignore_index=True).dropna(subset=["date"])
    df = df[df["title"].str.len() > 0].drop_duplicates(["ticker", "date", "title"]).reset_index(drop=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("[news] %s rows read, %s panel headlines, %s unique titles", f"{n:,}", f"{len(df):,}",
             f"{df['title'].nunique():,}")
    return df


def score(titles: list[str], parts_dir: Path, model_name: str, device: str, bs: int, max_len: int = 64):
    """FinBERT probabilities for every title, in resumable parts (title order sorted by length within a part)."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    parts_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    if device == "cuda":
        model = model.half()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    i_pos, i_neg = labels["positive"], labels["negative"]
    t0, done = time.time(), 0
    for p, start in enumerate(range(0, len(titles), PART)):
        path = parts_dir / f"part_{p:04d}.parquet"
        chunk = titles[start:start + PART]
        if path.exists():
            done += len(chunk)
            continue
        order = np.argsort([len(t) for t in chunk])
        probs = np.zeros((len(chunk), 2), np.float32)
        with torch.no_grad():
            for k in range(0, len(order), bs):
                idx = order[k:k + bs]
                enc = tok([chunk[i] for i in idx], padding=True, truncation=True, max_length=max_len,
                          return_tensors="pt").to(device)
                pr = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
                probs[idx] = pr[:, [i_pos, i_neg]]
        pd.DataFrame({"title": chunk, "p_pos": probs[:, 0], "p_neg": probs[:, 1]}).to_parquet(path, index=False)
        done += len(chunk)
        rate = done / max(time.time() - t0, 1e-9)
        log.info("[news] scored %s / %s titles (%.0f per s, about %.0f min left)", f"{done:,}", f"{len(titles):,}",
                 rate, (len(titles) - done) / max(rate, 1e-9) / 60)
    return pd.concat([pd.read_parquet(f) for f in sorted(parts_dir.glob("part_*.parquet"))], ignore_index=True)


def aggregate(news: pd.DataFrame, scores: pd.DataFrame, days: pd.DatetimeIndex, tickers: np.ndarray, out: Path):
    news = news.merge(scores.drop_duplicates("title"), on="title", how="inner")
    k = days.searchsorted(news["date"].to_numpy(), side="right")         # first trading day strictly after D
    col = pd.Series(np.arange(len(tickers)), index=pd.Index(tickers.astype(str)))
    ok = (k < len(days)) & (news["date"].to_numpy() >= days[0]) & news["ticker"].isin(col.index).to_numpy()
    g = pd.DataFrame({"d": k[ok], "t": col[news["ticker"][ok]].to_numpy(),
                      "s": (news["p_pos"] - news["p_neg"]).to_numpy()[ok]})
    agg = g.groupby(["d", "t"])["s"].agg(["mean", "size"]).reset_index()
    D, T = len(days), len(tickers)
    sent, lcount, has = (np.zeros((D, T), np.float32) for _ in range(3))
    sent[agg["d"], agg["t"]] = agg["mean"]
    lcount[agg["d"], agg["t"]] = np.log1p(agg["size"])
    has[agg["d"], agg["t"]] = 1
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, sent=sent, lcount=lcount, has=has, days=days.to_numpy(), tickers=tickers)
    yrs = days.year.to_numpy()
    cover = {int(y): round(float(has[yrs == y].mean()), 4) for y in np.unique(yrs)}
    log.info("[news] %s matched headlines; share of stock-days with news by year: %s", f"{int(ok.sum()):,}", cover)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="main repo root")
    ap.add_argument("--panel", type=Path, default=None, help="default: <root>/data/processed/panel/panel_1000.npz")
    ap.add_argument("--model", default="ProsusAI/finbert", help="Hugging Face name or local folder")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--batch", type=int, default=256)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root = a.root
    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    z = np.load(a.panel or root / "data/processed/panel/panel_1000.npz", allow_pickle=True)
    days, tickers = pd.to_datetime(z["days"]), z["tickers"].astype(str)
    universe = set(tickers[np.unique(z["univ"])])
    news = extract(root / "data/raw/fnspid/nasdaq_exteral_data.csv", universe,
                   root / "data/processed/news/headlines_panel.parquet")
    titles = sorted(news["title"].unique())
    log.info("[news] scoring %s unique titles on %s", f"{len(titles):,}", device)
    scores = score(titles, root / "data/processed/news/scores", a.model, device, a.batch)
    aggregate(news, scores, days, tickers, root / "data/processed/panel/news.npz")


if __name__ == "__main__":
    main()
