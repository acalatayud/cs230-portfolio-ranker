"""Optional: score FNSPID news with FinBERT and save daily sentiment per stock.

  python -m portfolio_ranker.data.news --inspect --news data/nasdaq_exteral_data.csv  # columns first
  python -m portfolio_ranker.data.news --news data/nasdaq_exteral_data.csv           # GPU helps a lot
  python -m portfolio_ranker.data.news --news ... --mock --max-rows 50000            # without FinBERT

Download the news file listed in FNSPID's README (it is large). Every article
is moved to the NEXT trading day after its date, so news published after the
close can never leak into that day's features.
Writes <data-dir>/news_sentiment.pkl = {"score": date x ticker, "count": date x ticker}.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_DIR, END, START, UNIVERSE


def finbert_scorer(batch_size=64):
    from transformers import pipeline
    clf = pipeline("text-classification", model="ProsusAI/finbert", top_k=None,
                   truncation=True, device=0 if _has_gpu() else -1)

    def score(texts):
        out = clf(list(texts), batch_size=batch_size)
        res = []
        for labels in out:
            p = {d["label"].lower(): d["score"] for d in labels}
            res.append(p.get("positive", 0.0) - p.get("negative", 0.0))
        return np.array(res)
    return score


def _has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--news", required=True)
    ap.add_argument("--date-col", default="Date")
    ap.add_argument("--ticker-col", default="Stock_symbol")
    ap.add_argument("--text-col", default="Article_title")
    ap.add_argument("--inspect", action="store_true", help="print the columns and a few rows, then stop")
    ap.add_argument("--mock", action="store_true", help="random scores instead of FinBERT (testing only)")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--chunksize", type=int, default=200_000)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = ap.parse_args()

    if args.inspect:
        print(pd.read_csv(args.news, nrows=5).T)
        return
    score = (lambda texts: np.random.default_rng(0).uniform(-1, 1, len(texts))) if args.mock else finbert_scorer()
    trading_days = pd.bdate_range(START, END, inclusive="left")
    parts, seen = [], 0
    for chunk in pd.read_csv(args.news, chunksize=args.chunksize,
                             usecols=[args.date_col, args.ticker_col, args.text_col]):
        chunk = chunk[chunk[args.ticker_col].isin(UNIVERSE)].dropna()
        if chunk.empty:
            continue
        day = pd.to_datetime(chunk[args.date_col], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
        nxt = trading_days.searchsorted(day, side="right")          # next trading day after the date
        ok = (nxt < len(trading_days)) & day.notna().to_numpy()
        chunk, nxt = chunk[ok], nxt[ok]
        chunk = chunk.assign(date=trading_days[nxt], score=score(chunk[args.text_col].astype(str)))
        parts.append(chunk[["date", args.ticker_col, "score"]].rename(columns={args.ticker_col: "ticker"}))
        seen += len(chunk)
        print(f"  scored {seen:,} articles")
        if args.max_rows and seen >= args.max_rows:
            break
    news = pd.concat(parts)
    g = news.groupby(["date", "ticker"])["score"]
    out = {"score": g.mean().unstack(), "count": g.size().unstack()}
    args.data_dir.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, args.data_dir / "news_sentiment.pkl")
    print(f"saved {args.data_dir / 'news_sentiment.pkl'}: {len(news):,} articles, "
          f"{out['count'].shape[1]} stocks, {out['count'].shape[0]} days")


if __name__ == "__main__":
    main()
