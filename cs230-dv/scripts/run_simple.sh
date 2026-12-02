#!/bin/sh
# Development runs of the simple policy (ours), 2015-01 to 2020-06. Run from cs230-dv/. About 4-6 hours on a Mac.
#   1. GRU risk forecaster on prices, 3 seeds, refit every year through 2023 -> <data>/forecasts/deep_risk_price.npz
#   2. simple_500        500 stocks, with ablations (HAR / Ledoit-Wolf risk, no bands, no controller, learned v2)
#   3. simple_1000       1000 stocks
#   4. simple_1000_cost25  1000 stocks, 25 bp beyond the 500 most traded
#   5. simple_500_news_risk  the risk forecast from the GRU with news and earnings (needs run_v2.sh step 1)
# Nothing here touches the 2021-2023 test years (forecast scores stop at 2020; --split val).
# PY: a Python with torch, cvxpy, scikit-learn (default: the main repo's .venv). Data: $PR_DATA_ROOT or
# <main repo>/data/processed (see panel/config.py).
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-../.venv/bin/python}
export PYTORCH_ENABLE_MPS_FALLBACK=1
step() { echo "=== $(date '+%m-%d %H:%M') $1"; }
run() { $PY train.py --model_dir "experiments/$1" --workers 6 && $PY evaluate.py --model_dir "experiments/$1" --workers 6; }

step "1/5 GRU risk forecaster (prices)"
$PY build_forecasts.py --model_dir experiments/forecasters/gru_risk_price --device mps
step "2/5 simple_500 (with ablations)";        run simple_500
step "3/5 simple_1000";                        run simple_1000
step "4/5 simple_1000_cost25";                 run simple_1000_cost25
step "5/5 simple_500_news_risk"
if [ -f "${PR_DATA_ROOT:-../data/processed}/forecasts/deep_price_news_earn.npz" ]; then run simple_500_news_risk
else echo "skipped: no deep_price_news_earn.npz yet (scripts/run_v2.sh step 1)"; fi
step "done"
$PY synthesize_results.py --parent_dir experiments --split val --match avg_CE_pct
