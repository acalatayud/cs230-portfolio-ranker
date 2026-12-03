#!/bin/sh
# Rebuild the stage-2 reference outputs in tests/golden_panel/ with the code of one commit (default: the one in
# SOURCE_COMMIT, the last commit before the CS230 restructuring, i.e. the code behind the v2 results).
# The commit's src/ is extracted to a temporary folder, so this works whatever the working tree holds.
#
#   cd cs230-dv && PY=<python with torch, cvxpy, scikit-learn> sh tests/golden_panel/regenerate_from_commit.sh
#
# About 5-15 minutes on a laptop CPU. To regenerate from the current code instead (after a deliberate change),
# use: python tests/test_golden_panel.py --regenerate
set -eu
cd "$(dirname "$0")/../.."
COMMIT=${1:-$(head -n 1 tests/golden_panel/SOURCE_COMMIT)}
PY=${PY:-python}
GOLDEN=tests/golden_panel
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

git -C "$(git rev-parse --show-toplevel)" archive --prefix=src/ "${COMMIT}:cs230-dv/src" | tar -x -C "$TMP"     # the commit's cs230-dv/src -> $TMP/src
export PYTHONPATH="$TMP/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "== forecasters on the synthetic panel (code at $COMMIT)"
$PY -m portfolio_ranker.panel.forecast --synthetic --seeds 1 --max-epochs 2 --device cpu --out "$TMP/forecasts"

echo "== rolling-origin evaluation on the synthetic panel"
$PY -m portfolio_ranker.panel.run "$TMP/run" --synthetic --seeds 1 --wf-folds 1 --wf-epochs 1 --wf-seeds 1 \
  --published-seeds 1 --ablations --forecasts "$TMP/forecasts/deep_price.npz" --har "$TMP/forecasts/har.npz" \
  --device cpu --threads 1 --workers 1

rm -rf "$GOLDEN/forecasts" "$GOLDEN/val"
mkdir -p "$GOLDEN/forecasts" "$GOLDEN/val"
cp "$TMP/forecasts/har.npz" "$TMP/forecasts/deep_price.npz" "$GOLDEN/forecasts/"
cp "$TMP/forecasts/deep_price_training.csv" "$GOLDEN/forecasts/forecast_training.csv"
cp "$TMP/forecasts/deep_price_scores.csv" "$GOLDEN/forecasts/forecast_scores.csv"
for f in "$TMP"/run/*; do
  case "$(basename "$f")" in run.json|run.log) ;; *) cp "$f" "$GOLDEN/val/" ;; esac
done
echo "== written to $GOLDEN/forecasts and $GOLDEN/val"
ls -la "$GOLDEN/forecasts" "$GOLDEN/val"
