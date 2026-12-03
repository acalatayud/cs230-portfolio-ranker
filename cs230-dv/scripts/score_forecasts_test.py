"""Score the saved forecasts on every year, including the 2021-2023 test years.

Reads the forecast files written by scripts/run_final_dev.sh. Trains nothing and overwrites no forecast.
Run from the main repo root, after the test run:

  PYTHONPATH=cs230-dv/src .venv/bin/python cs230-dv/scripts/score_forecasts_test.py
"""
from pathlib import Path

import numpy as np

from portfolio_ranker.panel.data import load_panel
from portfolio_ranker.panel.features import load_industry
from portfolio_ranker.panel.forecast import evaluate

PANEL = Path("data/processed/panel/panel_1000.npz")
INDUSTRY = Path("data/processed/earnings/industry.csv")
FORECASTS = Path("data/processed/forecasts")
OUT = Path("cs230-dv/experiments/forecasters")


def main() -> None:
    P = load_panel(PANEL)
    load_industry(P, INDUSTRY)
    har = np.load(FORECASTS / "har.npz", allow_pickle=True)["sigma"]
    OUT.mkdir(parents=True, exist_ok=True)
    for tag in ("deep_price_news_earn", "deep_price"):
        z = np.load(FORECASTS / f"{tag}.npz", allow_pickle=True)
        scores = evaluate(P, z["sigma"], z["alpha"], har, until=2023)
        scores.to_csv(OUT / f"{tag}_scores_2012_2023.csv", index=False)
        print(f"\n{tag}\n{scores.round(4).to_string(index=False)}")
        test = scores[scores["year"] >= 2021].mean(numeric_only=True).drop("year")
        print(f"\n{tag}, mean over 2021-2023\n{test.round(4).to_string()}")


if __name__ == "__main__":
    main()
