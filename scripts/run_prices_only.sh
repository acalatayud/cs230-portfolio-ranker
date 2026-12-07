#!/bin/sh
# The whole system on forecasts trained on prices only: no news, no earnings, 500 stocks, with ablations and
# without DeepPPP. Development years, then the test years. From the repo root; about 40 minutes each.
# Needs data/processed/forecasts/deep_price.npz and har.npz (the prices-only forecaster run).
# This comparison was added after the test results were seen, so it is not part of the pre-registered
# comparison. The evaluation refuses to overwrite a finished test run.
export PYTHONPATH=src
PY=.venv/bin/python
F=data/processed/forecasts
COMMON="--panel data/processed/panel/panel_1000.npz --top-n 500 --forecasts $F/deep_price.npz \
  --har $F/har.npz --device cpu --workers 6 --ablations --no-published"

echo "=== $(date '+%m-%d %H:%M') prices only, development, 500 stocks"
$PY -m portfolio_ranker.panel.run experiments/prices_only_dev_500 $COMMON
echo "=== $(date '+%m-%d %H:%M') prices only, test, 500 stocks"
$PY -m portfolio_ranker.panel.run experiments/prices_only_test_500 $COMMON --test
echo "=== $(date '+%m-%d %H:%M') done"
