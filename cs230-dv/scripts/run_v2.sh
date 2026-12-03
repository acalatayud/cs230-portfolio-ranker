#!/bin/sh
# The certified ranker v2 runs (learned policy, news, earnings, return forecast behind the skill gate), 2015-01 to
# 2020-06, kept to reproduce the v2 results. Run from cs230-dv/. About 14 hours on a Mac.
#   1. GRU risk and return forecasters with news + earnings, 3 seeds -> <data>/forecasts/deep_price_news_earn.npz
#   2. v2_500 (with ablations)   3. v2_1000 (with ablations)   4. v2_1000_cost25
#   5. GRU forecasters on prices only (do news and earnings help?) -> <data>/forecasts/deep_price.npz
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-../.venv/bin/python}
export PYTORCH_ENABLE_MPS_FALLBACK=1
step() { echo "=== $(date '+%m-%d %H:%M') $1"; }
run() { $PY train.py --model_dir "experiments/$1" --workers 6 && $PY evaluate.py --model_dir "experiments/$1" --workers 6; }

step "1/5 forecasters, news + earnings"
$PY build_forecasts.py --model_dir experiments/forecasters/deep_price_news_earn --device mps
step "2/5 v2_500";         run v2_500
step "3/5 v2_1000";        run v2_1000
step "4/5 v2_1000_cost25"; run v2_1000_cost25
step "5/5 forecasters, prices only"
$PY build_forecasts.py --model_dir experiments/forecasters/deep_price --device mps
step "done"
