#!/bin/sh
# Final development chain on the Mac (run from the main repo root). About 14 hours in total.
#   1. deep forecasters with news + earnings, 3 seeds, through 2023        -> deep_price_news_earn.npz
#   2. development evaluation, 500 stocks, with ablations                   -> experiments/v2_dev_500
#   3. development evaluation, 1000 stocks, with ablations                  -> experiments/v2_dev_1000
#   4. 1000 stocks with 25 bp cost beyond the 500 most traded               -> experiments/v2_dev_1000_cost25
#   5. deep forecasters on prices only (do news and earnings help?)         -> deep_price.npz
# Nothing here touches the 2021-2023 test years (forecast scores stop at 2020; no --test).
export PYTHONPATH=cs230-dv/src PYTORCH_ENABLE_MPS_FALLBACK=1
PY=.venv/bin/python
F=data/processed/forecasts
COMMON="--panel data/processed/panel/panel_1000.npz --news data/processed/panel/news.npz \
  --earnings data/processed/earnings --forecasts $F/deep_price_news_earn.npz --har $F/har.npz \
  --device cpu --workers 6"
step() { echo "=== $(date '+%m-%d %H:%M') $1"; }

step "1/5 forecasters, news + earnings"
$PY -m portfolio_ranker.panel.forecast --panel data/processed/panel/panel_1000.npz \
  --news data/processed/panel/news.npz --earnings data/processed/earnings --out $F --device mps || exit 1
step "2/5 development run, 500 stocks"
$PY -m portfolio_ranker.panel.run cs230-dv/experiments/v2_dev_500 $COMMON --top-n 500 --ablations
step "3/5 development run, 1000 stocks"
$PY -m portfolio_ranker.panel.run cs230-dv/experiments/v2_dev_1000 $COMMON --ablations
step "4/5 development run, 1000 stocks, 25 bp beyond the top 500"
$PY -m portfolio_ranker.panel.run cs230-dv/experiments/v2_dev_1000_cost25 $COMMON --illiquid-cost 0.0025
step "5/5 forecasters, prices only"
$PY -m portfolio_ranker.panel.forecast --panel data/processed/panel/panel_1000.npz --out $F --device mps \
  --industry data/processed/earnings/industry.csv
step "done"
