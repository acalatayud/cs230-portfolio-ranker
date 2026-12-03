#!/bin/sh
# The test years, 2021-01 to 2023-11. Run ONCE, from cs230-dv/, and only after experiments/PREREGISTERED.md is
# filled in and committed. Needs the forecasts from scripts/run_simple.sh. evaluate.py refuses a second test run.
set -eu
cd "$(dirname "$0")/.."
PY=${PY:-../.venv/bin/python}
for exp in simple_500 simple_1000; do
  echo "=== $(date '+%m-%d %H:%M') test, $exp"
  $PY train.py --model_dir "experiments/$exp" --split test --workers 6
  $PY evaluate.py --model_dir "experiments/$exp" --split test --workers 6
done
echo "=== $(date '+%m-%d %H:%M') done"
$PY synthesize_results.py --parent_dir experiments --split test --match avg_CE_pct
