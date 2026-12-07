#!/usr/bin/env bash
# Rebuild every derived file and result reported in the milestone, in order, then the work done after it (step 8).
# Run from the repository root after scripts/download_raw_data.sh has filled data/raw/.
# Needs an NVIDIA GPU (forecasters, FinBERT) and ~16 GB RAM; about 2.5 hours on an RTX 3060 + 20 CPU threads.
set -euo pipefail
cd "$(dirname "$0")"
PY="uv run python"
mkdir -p data/processed/{prices,edgar,panel,news,forecasts,results,models}

echo "== 1. data: prices, EDGAR ticker map, weekly panel"
$PY src/build_prices.py
$PY src/build_edgar_map.py
$PY src/build_panel.py

echo "== 2. non-learned baselines (cash, SPY+cash, 1/N, Markowitz variants)"
$PY src/baselines.py --names cash,spy_cash,ew,ew_cash,plugin_const --tag _fast
$PY src/baselines.py --names markowitz --tag _markowitz

echo "== 3. news: extract tagged headlines, FinBERT scores, daily features"
$PY src/build_news.py
$PY src/finbert_news.py

echo "== 4. forecasters: 4 encoders x {risk, return} x {prices, +news} x 3 seeds (Adam)"
bash src/run_sweep.sh
$PY src/linear_alpha.py

echo "== 5. Markowitz with forecasts"
$PY src/plugin.py eval --encoders gru,lstm,transformer,cnn --modes full,risk
$PY src/plugin.py eval --encoders gru,lstm,transformer,cnn,linear --modes alpha --tag _alpha
$PY src/plugin.py eval --encoders gru_news,lstm_news,transformer_news,cnn_news --modes risk,alpha --tag _news

echo "== 6. rankers: on equal-returns Markowitz, and on the main baseline (GRU+news risk forecasts)"
$PY src/plugin.py base
$PY src/ranker.py --seeds 0,1,2 --milestone
$PY src/forecast_train_weeks.py gru_news_s0 gru_news_s1 gru_news_s2
$PY src/plugin.py base --sigma gru_news
$PY src/ranker.py --seeds 0,1,2 --sigma gru_news --milestone

echo "== 7. tables and checks reported in the milestone"
$PY src/report.py
$PY src/analysis_deltas.py
$PY src/analysis_simple_signals.py
$PY src/analysis_news_timing.py

echo "== 8. after the milestone: constrained ranker (hard cap, bounded correction, baseline's cash share),"
echo "      its capacity ablation, and the linear ranker stopped on held-out training weeks"
$PY src/ranker.py --seeds 0,1,2 --sigma gru_news
$PY src/ranker_ablation.py --run
$PY src/ranker.py --seeds 0,1,2 --sigma gru_news --arch linear --select train_dev --epochs 30 --patience 30 \
  --name ranker_linear_sigma_gru_news
echo "      forecasters on raw price windows vs calculated features"
$PY src/build_candles.py
$PY src/forecaster_inputs.py --run
echo "      rankers with a goal-conditioned share in stocks, for the four investors and for loss-averse ones"
GOAL="--seeds 0,1,2 --sigma gru_news --cash goal --expo_lr 10 --lr_decay cosine --epochs 150 --select last"
$PY src/ranker.py $GOAL --arch none --name ranker_expo_sigma_gru_news
$PY src/ranker.py $GOAL --arch linear --name ranker_linexpo_sigma_gru_news
$PY src/ranker.py $GOAL --arch none --kappa 0.1 --name ranker_expo_la_sigma_gru_news
$PY src/ranker.py $GOAL --arch linear --kappa 0.1 --name ranker_linexpo_la_sigma_gru_news
$PY src/report.py
$PY src/analysis_deltas.py
echo "== done"
