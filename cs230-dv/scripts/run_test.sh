#!/bin/sh
# The test years, 2021-01 to 2023-11. Run ONCE, from the main repo root, and only after
# experiments/PREREGISTERED.md is filled in and committed. About 4 hours.
# Needs data/processed/forecasts/deep_price_news_earn.npz from scripts/run_final_dev.sh.
# The evaluation refuses to overwrite a finished test run.
export PYTHONPATH=cs230-dv/src
PY=.venv/bin/python
F=data/processed/forecasts
COMMON="--panel data/processed/panel/panel_1000.npz --news data/processed/panel/news.npz \
  --earnings data/processed/earnings --forecasts $F/deep_price_news_earn.npz --har $F/har.npz \
  --device cpu --workers 6 --ablations --test"

echo "=== $(date '+%m-%d %H:%M') test, 500 stocks"
$PY -m portfolio_ranker.panel.run cs230-dv/experiments/v2_test_500 $COMMON --top-n 500
echo "=== $(date '+%m-%d %H:%M') test, 1000 stocks"
$PY -m portfolio_ranker.panel.run cs230-dv/experiments/v2_test_1000 $COMMON
echo "=== $(date '+%m-%d %H:%M') done"
