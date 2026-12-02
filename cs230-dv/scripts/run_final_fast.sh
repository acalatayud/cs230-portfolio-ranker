#!/bin/sh
# Shorter final development chain on the Mac (run from the main repo root). About 6.5 hours in total.
# Differences from run_final_dev.sh: the forecasters use 2 seeds, ablations run on 500 stocks only, the cost check
# uses 1 seed without DeepPPP, and the price-only forecaster is left to its 1-seed preview (preview2_price).
#   1. deep forecasters with news + earnings, 2 seeds, through 2023        -> deep_price_news_earn.npz   (~3.5 h)
#   2. development evaluation, 500 stocks, with ablations                   -> experiments/v2_dev_500      (~1.5 h)
#   3. development evaluation, 1000 stocks                                  -> experiments/v2_dev_1000     (~1.2 h)
#   4. 1000 stocks with 25 bp cost beyond the 500 most traded               -> experiments/v2_dev_1000_cost25 (~0.7 h)
# Nothing here touches the 2021-2023 test years (forecast scores stop at 2020; no --test).
export PYTHONPATH=cs230-dv/src PYTORCH_ENABLE_MPS_FALLBACK=1
PY=.venv/bin/python
F=data/processed/forecasts
COMMON="--panel data/processed/panel/panel_1000.npz --news data/processed/panel/news.npz \
  --earnings data/processed/earnings --forecasts $F/deep_price_news_earn.npz --har $F/har.npz \
  --device cpu --workers 6"
step() { echo "=== $(date '+%m-%d %H:%M') $1"; }

step "1/4 forecasters, news + earnings, 2 seeds"
$PY -m portfolio_ranker.panel.forecast --panel data/processed/panel/panel_1000.npz \
  --news data/processed/panel/news.npz --earnings data/processed/earnings --out $F --device mps --seeds 2 || exit 1
step "2/4 development run, 500 stocks, with ablations"
$PY -m portfolio_ranker.panel.run cs230-dv/experiments/v2_dev_500 $COMMON --top-n 500 --ablations
step "3/4 development run, 1000 stocks"
$PY -m portfolio_ranker.panel.run cs230-dv/experiments/v2_dev_1000 $COMMON
step "4/4 development run, 1000 stocks, 25 bp beyond the top 500 (1 seed, no DeepPPP)"
$PY -m portfolio_ranker.panel.run cs230-dv/experiments/v2_dev_1000_cost25 $COMMON --illiquid-cost 0.0025 \
  --seeds 1 --no-published
step "done"
