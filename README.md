# Learning to Rank Stock Portfolios for Different Investor Goals

Stanford CS230 (Deep Learning, Autumn 2026) project by Agustin Calatayud and Divyansh Vyas.

Each week, for a given investor (risk aversion γ, trading cost, current holdings), the system recommends a
long-only portfolio over the 500 most traded US stocks plus cash. GRU/LSTM networks (plus a Transformer and a 1D
CNN for comparison) forecast each stock's risk and return from 60 days of prices, volume and FinBERT headline
sentiment; Markowitz optimization with these forecasts is the main baseline; a goal-conditioned ranker learns
corrections to it, trained on the investor's realized after-cost utility.

## Repository layout

| Path | Contents |
|---|---|
| `src/build_prices.py`, `build_edgar_map.py`, `build_panel.py` | Clean FNSPID prices, classify tickers with EDGAR, build the weekly 500-stock universe |
| `src/build_news.py`, `finbert_news.py` | Extract ticker-tagged headlines, score them with FinBERT, daily news features |
| `src/common.py` | Splits, investor grid, backtest (buy-and-hold weeks, costs, utility), metrics, bootstrap |
| `src/forecaster.py`, `run_sweep.sh`, `linear_alpha.py` | Risk and return forecasters (GRU, LSTM, Transformer, 1D CNN), ridge baseline |
| `src/baselines.py`, `plugin.py` | Cash, SPY + cash, 1/N, Markowitz (historical means via PyPortfolioOpt; with forecasts via cvxpy/Clarabel) |
| `src/ranker.py`, `forecast_train_weeks.py` | Goal-conditioned ranker and its base portfolios |
| `src/curves.py` | Learning-curve figures written by every ranker and forecaster run |
| `src/ranker_ablation.py` | Capacity and regularization ablation of the ranker (linear, MLP widths 2 to 64, residual MLP, weight decay, bound) |
| `src/build_candles.py`, `forecaster_inputs.py` | Raw price windows for the forecasters, and the comparison of calculated, raw and combined inputs |
| `src/report.py`, `analysis_*.py` | Result tables, CE differences with bootstrap intervals, news-timing and classic-signal checks |
| `src/experiments/` | Rankers on walk-forward folds, the exposure rule on the baseline's risk miss, the comparison with the certified pipeline and the test run (see its `README.md`) |
| `final_report.md`, `figures/` | The final report and its figures; section 10 is built by `src/experiments/build_report.py` |
| `scripts/download_raw_data.sh` | Downloads the raw data into `data/raw/` |
| `run_all.sh` | Runs the whole pipeline in order |
| `data/processed/results/` | Run log (`runs.jsonl`: config, split dates and metrics of every run) and summary CSVs (`report_*.csv`: the tables of section 10 of the report) |
| `data/processed/results/curves/` | Per-epoch loss on train, train-dev, dev and validation of each run (`.csv`, `.png`; not in git) |

Strategy names in the code and in the milestone: `markowitz` = Markowitz with historical means;
`plugin_const` = Markowitz with equal expected returns; `plugin_<model>_risk` = Markowitz with that model's risk
forecasts (`plugin_gru_news_risk` is the main baseline); `plugin_<model>_alpha` = plus return forecasts;
`ranker_sigma_gru_news` / `ranker_v0` = ranker on the main baseline / on equal-returns Markowitz.

After the milestone: `ranker_v1_sigma_gru_news` is the ranker on the main baseline with the 10% cap enforced
inside the network, a bounded correction and the baseline's cash share (`src/ranker.py`; `--milestone` gives the
milestone ranker back). The backtest (`common.backtest`) now cuts any weight above the cap and records the largest
weight a strategy asked for. Each ranker run also writes its error analysis: `<name>_splits.csv` (CE minus
baseline on train, train-dev, dev and validation) and `<name>_worst_weeks.csv`. `ranker_linear_sigma_gru_news` is
the same ranker with a linear correction (13 parameters), stopped on the held-out training weeks; the ablation
table is `ranker_ablation.csv`. `ranker_expo_*` / `ranker_linexpo_*` add a learned multiplier on the share in
stocks that depends only on the investor (`--cash goal`), without / with the linear correction; `*_la_*` are the
same for loss-averse investors (`--kappa 0.1`: score = U minus 0.1 times the week's daily losses).
`forecaster_inputs.csv` compares the forecasters on calculated features, raw price windows and both.
`ranker.py --dropout` adds dropout after every hidden activation; `ranker_mlpreg_*` and `ranker_resreg_*` are the
MLP and the residual MLP with dropout 0.2 and weight decay 0.01.

## Reproducing the results

1. **Environment.** Python 3.12 and [uv](https://docs.astral.sh/uv/); `uv sync` installs the pinned versions
   (`pyproject.toml`, `uv.lock`). An NVIDIA GPU is needed for the forecasters and FinBERT (we used an RTX 3060).
2. **Raw data** (about 32 GB): `scripts/download_raw_data.sh` downloads FNSPID prices and news, SEC EDGAR bulk
   files, FRED series and the FinBERT weights into `data/raw/`. Raw data is read-only; everything derived goes to
   `data/processed/`.
3. **Run:** `bash run_all.sh` (about 2.5 hours). It rebuilds `data/processed/` and prints the tables.

Splits (by weekly decision date; each 5-day holding period ends before the next split): train 2010-01-08 to
2017-12-22, dev 2018 (early stopping only), validation 2019-01-04 to 2020-06-12, test 2021-01-08 to 2023-11-24
(not used yet). Seeds 0, 1, 2. GPU training is not bit-for-bit deterministic, so retrained numbers can differ
slightly from `runs.jsonl`.

## Data notes and licenses

- **FNSPID** (Dong, Fan and Peng, KDD 2024) is licensed CC BY-NC 4.0 (non-commercial use). Its price files were
  joined from separate downloads: returns on 2015-01-02, 2020-04-02, 2020-07-02 and 2020-07-06 are removed, and the
  panel contains almost only surviving companies, so results are survivor-biased.
- News timestamps are dates only; news dated D is used from the first trading day after D
  (`src/analysis_news_timing.py` shows that same-day use would leak).
- SEC EDGAR and FRED data are public. FinBERT: `ProsusAI/finbert` on Hugging Face.
