"""Stage 2: the certified ranker on the main repo's FNSPID panel (500 or 1000 stocks, universe changing weekly),
with point-in-time news, earnings and deep risk/return forecasts, a corrected backtest and rolling-origin
evaluation. Reads the main repo's panel.npz (and optional news.npz, earnings events, forecast files) but does not
import its code.

  config.py       fixed protocol settings (evaluation years, cost, investors, data root)
  params.py       hyperparameters (experiments/<name>/params.json, "pipeline": "panel" or "panel_forecast")
  data.py         the weekly panel; features.py point-in-time features; targets.py forecast labels
  forecasters.py  the deep forecaster network; forecast.py its yearly training and the HAR reference
  simple.py       ours: one shared mix (cost-aware Markowitz with the GRU risk forecast), a Merton share each
  policy.py       arrays, decisions and training on the panel: the certified ranker v2 and DeepPPP
  checkpoints.py  per-year model files; skill.py the return forecast's skill gate (v2)
  baselines.py    Markowitz and SPY + cash
  experiment.py   rolling-origin train / evaluate; reporting.py the result tables; backtest.py the backtest
  earnings.py, news_build.py   build the earnings and FinBERT news inputs (run once)

Entry points (cs230-dv/): build_forecasts.py, train.py, evaluate.py; python -m portfolio_ranker.panel.run.
"""
