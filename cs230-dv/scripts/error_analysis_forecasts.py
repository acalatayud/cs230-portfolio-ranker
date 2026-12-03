"""Where does the risk forecaster gain, and where not? Splits its error by kind of stock-week.

Reads saved forecasts only; trains nothing. For each group of stock-weeks it reports the QLIKE gain (lower
QLIKE is better, so a positive gain means the first model is more accurate):
  news_gain   GRU on prices only  minus  GRU with news and earnings   (what news and earnings add)
  gru_gain    HAR                 minus  GRU on prices only           (what the GRU adds)
Each gain is averaged inside the group every week, then over weeks; the standard error is over weeks.

Run from the main repo root:

  PYTHONPATH=cs230-dv/src .venv/bin/python cs230-dv/scripts/error_analysis_forecasts.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from portfolio_ranker.panel.data import load_panel
from portfolio_ranker.panel.features import load_earnings, load_news
from portfolio_ranker.panel.forecast import targets

PANEL = Path("data/processed/panel/panel_1000.npz")
NEWS = Path("data/processed/panel/news.npz")
EARNINGS = Path("data/processed/earnings")
FORECASTS = Path("data/processed/forecasts")
OUT = Path("cs230-dv/experiments/forecasters/error_analysis.csv")


def qlike(sigma: np.ndarray, rv: np.ndarray) -> np.ndarray:
    s2 = np.maximum(sigma, 1e-4) ** 2
    return np.log(s2) + rv / s2


def terciles(x: np.ndarray, names) -> np.ndarray:
    """Label each stock by the third of the week's universe it falls in (lowest x first)."""
    rank = np.argsort(np.argsort(x))
    return np.asarray(names)[np.minimum(rank * 3 // len(x), 2)]


def main() -> None:
    P = load_panel(PANEL)
    load_news(P, NEWS)
    load_earnings(P, EARNINGS)
    full = np.load(FORECASTS / "deep_price_news_earn.npz", allow_pickle=True)["sigma"]
    price = np.load(FORECASTS / "deep_price.npz", allow_pickle=True)["sigma"]
    har = np.load(FORECASTS / "har.npz", allow_pickle=True)["sigma"]
    count = np.expm1(P.extra["news_lcount"])
    ann = P.extra["earn_ann"]

    rows = []
    for w in range(P.n_weeks):
        t, idx, n = int(P.dec_idx[w]), P.univ[w], P.hold_len(w)
        f, p, h = full[w, idx], price[w, idx], har[w, idx]
        if n < 1 or not (np.isfinite(f).all() and np.isfinite(p).all() and np.isfinite(h).all()):
            continue
        rv = targets(P, w)[0]
        q_full, q_price, q_har = qlike(f, rv), qlike(p, rv), qlike(h, rv)
        year = P.date(w).year
        position = np.arange(len(idx))                       # the universe is sorted by dollar volume
        groups = {
            "All stock-weeks": np.full(len(idx), "all"),
            "Period": np.full(len(idx), "development years (2012-2020)" if year <= 2020 else "test years (2021-2023)"),
            "News in the last 5 days": np.where(count[t - 4:t + 1][:, idx].sum(0) > 0, "yes", "no"),
            "Earnings release during the week": np.where(ann[t + 1:t + 1 + n][:, idx].max(0) > 0, "yes", "no"),
            "Trading volume": terciles(position, ["most traded third", "middle third", "least traded third"]),
            "Volatility (HAR forecast)": terciles(h, ["calmest third", "middle third", "most volatile third"]),
        }
        for split, label in groups.items():
            for g in np.unique(label):
                m = label == g
                rows.append(dict(split=split, group=g, week=w, stocks=int(m.sum()),
                                 news_gain=float((q_price[m] - q_full[m]).mean()),
                                 gru_gain=float((q_har[m] - q_price[m]).mean())))

    df = pd.DataFrame(rows)
    total = df[df["split"] == "All stock-weeks"]["stocks"].sum()

    def summarize(g: pd.DataFrame) -> pd.Series:
        k = np.sqrt(len(g))
        return pd.Series({
            "weeks": len(g),
            "share_of_stock_weeks": g["stocks"].sum() / total,
            "news_gain": g["news_gain"].mean(), "news_gain_se": g["news_gain"].std() / k,
            "gru_gain": g["gru_gain"].mean(), "gru_gain_se": g["gru_gain"].std() / k,
        })

    order = {s: i for i, s in enumerate(df["split"].unique())}
    out = df.groupby(["split", "group"])[["stocks", "news_gain", "gru_gain"]].apply(summarize).reset_index()
    out = out.sort_values("split", key=lambda s: s.map(order), kind="stable")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    print("| Split | Group | Share of stock-weeks | Gain from news and earnings | Gain of the GRU over HAR |")
    print("|---|---|---|---|---|")
    for r in out.itertuples():
        print(f"| {r.split} | {r.group} | {100 * r.share_of_stock_weeks:.0f}% | "
              f"{r.news_gain:+.3f} ± {r.news_gain_se:.3f} | {r.gru_gain:+.3f} ± {r.gru_gain_se:.3f} |")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
