#!/usr/bin/env bash
# Forecaster sweep with Adam: risk (vol) and return (alpha) models, without and with news, 4 encoders x 3 seeds.
# Usage: bash src/run_sweep.sh   (from the project root; logs in data/processed/results/forecaster_*.log)
set -u
UV=${UV:-uv}
for news in "" "--news"; do
  for target in vol alpha; do
    for enc in gru lstm transformer cnn; do
      for s in 0 1 2; do
        tag="${target}_${enc}${news:+_news}_s${s}"
        $UV run python src/forecaster.py --encoder $enc --seed $s --target $target \
          --mu_loss mse --opt adam --steps 100 --epochs 40 --patience 5 --lr 3e-4 $news \
          > data/processed/results/forecaster_${tag}.log 2>&1 || echo "FAILED $tag"
      done
    done
  done
done
echo SWEEP_DONE
