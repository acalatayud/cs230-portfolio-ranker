# Learning to Rank Stock Portfolios for Different Investor Goals

Stanford CS230 (Deep Learning, Autumn 2026) project by Agustin Calatayud and Divyansh Vyas.

Each week the system recommends a long-only stock portfolio plus cash for several investors with different
goals: how much risk they accept, how much they dislike losses, and a weekly loss limit. It works on the 500 or
1000 most traded US stocks. GRU networks forecast each stock's risk and return from 60 days of prices, volume
and FinBERT headline sentiment, plus SEC earnings data. Two families of policies turn the forecasts into
portfolios:

- **A policy with guarantees** (`src/portfolio_ranker/`): one stock mix shared by all investors and a share
  invested that falls with caution, so a more cautious investor never holds more of any stock.
- **Rankers** (`src/ranker.py`, `src/experiments/`): small networks that correct each investor's Markowitz
  portfolio.

The experiments and their numbers are in [`EXPERIMENTS.md`](EXPERIMENTS.md) and [`docs/EXPERIMENTS_POLICY.md`](docs/EXPERIMENTS_POLICY.md).

## Project structure

The repository follows the CS230 project layout: one entry script per step, hyperparameters in a `params.json`
per experiment folder, and the model, data and utility code in a package.

```
.
├── build_dataset.py          download the data and report the splits
├── train.py                  train the model of an experiment folder
├── evaluate.py               backtest it on a split
├── search_hyperparams.py     one child experiment per hyperparameter value
├── synthesize_results.py     one table across experiments
├── experiments/              one folder per experiment: params.json or run.json, and result tables
├── data/                     raw and processed data (not in git, except the run log and summary tables)
├── src/
│   ├── portfolio_ranker/     the policy with guarantees
│   │   ├── data/             data sources, features, splits (the data loaders)
│   │   ├── model/            networks, the loss (investor score), the loss-limit controller
│   │   ├── training/         training loops, walk-forward selection, early stopping
│   │   ├── strategies/       every portfolio rule behind one interface
│   │   ├── evaluation/       backtest, metrics, bootstrap
│   │   ├── panel/            500 and 1000 stocks: news, earnings, forecasters, skill gate, baselines
│   │   ├── params.py         hyperparameters (what params.json may contain)
│   │   └── utils.py          seeding, logging, checkpoints
│   ├── *.py                  the main pipeline: panel, FinBERT, forecasters, Markowitz baselines, rankers
│   └── experiments/          rankers on walk-forward folds, the risk-miss rule, their test run
├── scripts/                  run scripts and one-off analyses
├── tests/
├── figures/                  figures of the report
├── docs/                     reference notes and the policy's experiment log
└── run_all.sh                runs the main pipeline in order
```

| CS230 layout | Here |
|---|---|
| `build_dataset.py`, `train.py`, `evaluate.py`, `search_hyperparams.py`, `synthesize_results.py` | The same five scripts at the root. `train.py` and `evaluate.py` run every experiment folder: the 37-stock ones and the 500 and 1000-stock ones behind the report. |
| `experiments/<name>/params.json` | `experiments/base_model/params.json`, and one in each reported folder (`v2_dev_*`, `v2_test_*`, `prices_only_*`) |
| `model/net.py`, `model/data_loader.py` | `src/portfolio_ranker/model/` and `src/portfolio_ranker/data/` |
| `utils.py` | `src/portfolio_ranker/utils.py` |

A `params.json` with `"pipeline": "panel"` marks a 500 or 1000-stock experiment. For those folders `train.py`
trains the GRU forecasters and `evaluate.py` runs the rolling evaluation, in which the policy is refit every
January (`src/portfolio_ranker/cli/panel.py`). The main pipeline in `src/*.py` has its own runner, `run_all.sh`.

## The policy with guarantees

| Part | Architecture | Parameters |
|---|---|---|
| FinBERT | `ProsusAI/finbert`, pretrained and frozen. Scores each headline as positive minus negative. | about 110 million, not trained by us |
| Risk forecaster | 2-layer GRU (64 units) over 60 days of returns, range, volume and news; a 32-unit layer on 17 weekly features; linear output. Predicts next week's volatility. Loss: QLIKE. | about 40,000 |
| Return forecaster | The same network with two outputs: the stock's return over 1 week and over 4 weeks, with market and industry moves removed and scaled by volatility. Loss: minus the correlation (Pearson) between forecast and target within each week. | about 40,000 |
| Skill gate | No network. A running test on the return forecast's weekly rank correlation; the forecast is used only while the test shows it has skill. | 0 |
| Policy, structure | A cost-aware Markowitz mix built with the risk forecast, shared by all investors. A fixed rule sets each investor's share invested, falling with caution. No-trade bands. A controller caps exposure after losses. | 0 |
| Policy, trained ("certified ranker") | The same structure with learned adjustments: a linear score over 18 stock features shifts the mix, and two small networks (8 -> 32 -> outputs, ReLU) adjust the share invested and the band. | 760 |

Both forecasters are retrained every January on earlier years only, so every forecast is out of sample.

**Three guarantees, by construction:**
- **C1.** A more cautious investor never holds more of any stock than a less cautious one.
- **C2.** Each investor's loss limit is breached in at most a bounded share of weeks.
- **C3.** A return forecast with no skill is ever used with probability at most 10%.

It is compared with cash, SPY + cash, Markowitz with Ledoit-Wolf, HAR or GRU risk forecasts, and DeepPPP
(Simon, Weibels and Zimmermann, Management Science 2026; our reimplementation), as published and with a learned
cash share.

### Results

CE is the risk-adjusted return per investor in % per year, averaged over seven investors. 3 seeds.
Development is 2015-01 to 2020-06. The test is 2021-01 to 2023-12, run once after the comparison was fixed in
`experiments/PREREGISTERED.md`.

| Strategy | Development, 500 | Development, 1000 | Test, 500 | Test, 1000 | Consistency violations, per stock |
|---|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +2.2 | +2.2 | |
| Ours, structure only | +1.9 | +2.9 | -6.1 | -8.4 | 0% |
| Ours, trained | +1.3 | +1.8 | -4.5 | -4.4 | 0% |
| Markowitz + GRU risk | +0.7 | +0.3 | -7.2 | -7.7 | 91-94% |
| DeepPPP + cash | -6.5 | -4.5 | -2.3 | -1.1 | 95-98% |
| DeepPPP as published | -14.0 | -14.8 | -15.4 | -12.3 | 98-100% |

- **The guarantee holds on the test years:** 0% consistency violations. The others break it stock by stock in
  85-100% of cases, and in portfolio risk in 0-13%.
- **Pre-registered comparison** (structure only minus Markowitz + GRU risk, test, 500 stocks): +1.1, with a
  95% interval of -0.8 to +3.1. Positive and not significant, as predicted. On 1000 stocks: -0.7 (-3.9 to +3.2).
- **The trained policy** is above every Markowitz version in all four runs. On the test its lead over
  Markowitz + GRU risk is +2.8 (+0.4 to +5.4) on 500 stocks. This was a secondary comparison.
- **News and earnings** improve the risk forecast, in weeks with an earnings release. Their effect on the
  portfolios is not established.
- **No stock strategy beat cash on the test years**, and DeepPPP with a cash share scored above ours, within
  noise.

The rankers' results are in `EXPERIMENTS.md` and `src/experiments/report_section10.md`.

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                # the pinned environment (pyproject.toml, uv.lock)
uv pip install -r requirements.txt     # extras for build_dataset.py and the tests
```

Nothing is installed as a package. The five entry scripts and pytest put `src/` on the path themselves; for
`python -m portfolio_ranker...` commands set `PYTHONPATH=src`.

## Running the code

Run everything from the repository root.

### 1. Raw data and the main pipeline

1. **Raw data** (about 32 GB): `scripts/download_raw_data.sh` downloads FNSPID prices and news, SEC EDGAR bulk
   files, FRED series and the FinBERT weights into `data/raw/`. Raw data is read-only; everything derived goes to
   `data/processed/`.
2. **Run:** `bash run_all.sh` (about 2.5 hours). It rebuilds `data/processed/` and prints the tables. An NVIDIA
   GPU is needed for the forecasters and FinBERT (we used an RTX 3060).

### 2. The 37-stock pipeline (about 30 minutes on a laptop)

```bash
.venv/bin/python build_dataset.py                                             # download prices, report the splits
.venv/bin/python train.py --model_dir experiments/base_model                  # train on data before 2019
.venv/bin/python evaluate.py --model_dir experiments/base_model --split val   # backtest on validation
.venv/bin/python search_hyperparams.py --parent_dir experiments/deviation_weight \
    --param ranker.certified.deviation_weight --values 0.1 0.5 1.0            # one child experiment per value
.venv/bin/python synthesize_results.py --parent_dir experiments --split val   # one table across experiments
```

An experiment is a folder with a `params.json`. To try a change, copy the folder, edit `params.json`, then train
and evaluate. `PYTHONPATH=src .venv/bin/python -m portfolio_ranker --synthetic` checks that the code runs, with
no data, in 30 seconds.

### 3. The policy on 500 and 1000 stocks (hours)

It needs the price panel in `data/processed/panel/` from step 1. On a Mac the forecasters use the Apple GPU
(`--device mps`); with an NVIDIA GPU use `--device cuda`.

**Extra download** (about 23 GB; the SEC asks for a contact in the User-Agent):

```bash
curl -fL -C - -o data/raw/fnspid/nasdaq_exteral_data.csv \
  https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv
curl -fL -A "research <your-email>" -o data/raw/edgar/companyfacts.zip \
  https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip
```

**News and earnings features** (about 1.5 hours, resumable):

```bash
export PYTHONPATH=src PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m portfolio_ranker.panel.news_build --root .    # FinBERT scores -> data/processed/panel/news.npz
.venv/bin/python -m portfolio_ranker.panel.earnings --root .      # earnings dates, surprises, industry codes
```

**One experiment.** Each reported folder has a `params.json` with the settings it was run with:

```bash
.venv/bin/python train.py --model_dir experiments/v2_dev_500                  # the GRU forecasters, 3 seeds
.venv/bin/python evaluate.py --model_dir experiments/v2_dev_500 --split val   # development years, 500 stocks
```

`train.py` skips the forecasters if their file already exists, and `evaluate.py` refuses to overwrite a folder
that already holds results unless `--force` is given. To try a change, copy a folder, edit its `params.json`,
and run the two commands on the copy.

**The whole development chain, 2015 to mid-2020** (about 14 hours):

```bash
sh scripts/run_final_dev.sh
```

It trains the forecasters with 3 seeds, then evaluates every strategy on 500 and 1000 stocks. Each result folder
gets a `summary.md` (start there), `ce_by_goal.csv`, `ce_by_year.csv`, `deltas.csv` (each strategy minus
Markowitz + GRU risk, with intervals), `vs_ours.csv` (the trained policy minus each strategy), `consistency.csv`,
`per_goal.csv`, `skill_gate.csv` and `run.json`.

**The test years.** These were run once, after `experiments/PREREGISTERED.md` was committed. Both ways of
running them refuse to overwrite the saved results:

```bash
.venv/bin/python evaluate.py --model_dir experiments/v2_test_500 --split test
sh scripts/run_test.sh
```

**Without news and earnings** (`experiments/prices_only_*`): `sh scripts/run_prices_only.sh`. This comparison
was added after the test results were seen.

`PYTHONPATH=src .venv/bin/python -m portfolio_ranker.panel.run /tmp/syn --synthetic --seeds 1` checks the code
on fake data, with no downloads.

### 4. The rankers

See [`src/experiments/README.md`](src/experiments/README.md) for the walk-forward folds, the risk-miss rule and
their test run.

## Tests

```bash
.venv/bin/python -m pytest -m "not slow"    # a few minutes
.venv/bin/python -m pytest                  # everything, including end-to-end runs
```

The tests that matter most change every price, headline and earnings event after a cutoff date and check that
nothing the model sees on or before that date changes.

## The main pipeline in `src/`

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
| `src/experiments/` | Rankers on walk-forward folds, the exposure rule on the baseline's risk miss, the comparison with the policy with guarantees and the test run (see its `README.md`) |
| `data/processed/results/` | Run log (`runs.jsonl`: config, split dates and metrics of every run) and summary CSVs (`report_*.csv`: the tables of section 10 of the report) |
| `data/processed/results/curves/` | Per-epoch loss on train, train-dev, dev and validation of each run (`.csv`, `.png`; not in git) |

Strategy names in the code: `markowitz` = Markowitz with historical means; `plugin_const` = Markowitz with equal
expected returns; `plugin_<model>_risk` = Markowitz with that model's risk forecasts (`plugin_gru_news_risk` is
the main baseline); `plugin_<model>_alpha` = plus return forecasts; `ranker_sigma_gru_news` / `ranker_v0` =
ranker on the main baseline / on equal-returns Markowitz.

`ranker_v1_sigma_gru_news` is the ranker on the main baseline with the 10% cap enforced inside the network, a
bounded correction and the baseline's cash share (`src/ranker.py`; `--milestone` gives the first ranker back).
The backtest (`common.backtest`) cuts any weight above the cap and records the largest weight a strategy asked
for. Each ranker run also writes its error analysis: `<name>_splits.csv` (CE minus baseline on train, train-dev,
dev and validation) and `<name>_worst_weeks.csv`. `ranker_linear_sigma_gru_news` is the same ranker with a
linear correction (13 parameters), stopped on the held-out training weeks; the ablation table is
`ranker_ablation.csv`. `ranker_expo_*` / `ranker_linexpo_*` add a learned multiplier on the share in stocks that
depends only on the investor (`--cash goal`), without / with the linear correction; `*_la_*` are the same for
loss-averse investors (`--kappa 0.1`: score = U minus 0.1 times the week's daily losses).
`forecaster_inputs.csv` compares the forecasters on calculated features, raw price windows and both.
`ranker.py --dropout` adds dropout after every hidden activation; `ranker_mlpreg_*` and `ranker_resreg_*` are the
MLP and the residual MLP with dropout 0.2 and weight decay 0.01.

Splits of the main pipeline (by weekly decision date; each 5-day holding period ends before the next split):
train 2010-01-08 to 2017-12-22, dev 2018 (early stopping only), validation 2019-01-04 to 2020-06-12, test
2021-01-08 to 2023-11-24. Seeds 0, 1, 2. GPU training is not bit-for-bit deterministic, so retrained numbers can
differ slightly from `runs.jsonl`.

## Data notes and licenses

- **FNSPID** (Dong, Fan and Peng, KDD 2024) is licensed CC BY-NC 4.0 (non-commercial use). Its price files were
  joined from separate downloads: returns on 2015-01-02, 2020-04-02, 2020-07-02 and 2020-07-06 are removed, and the
  panel contains almost only surviving companies, so results are survivor-biased.
- News timestamps are dates only; news dated D is used from the first trading day after D
  (`src/analysis_news_timing.py` shows that same-day use would leak).
- SEC EDGAR and FRED data are public. FinBERT: `ProsusAI/finbert` on Hugging Face.

## Where to read more

| File | Contents |
|---|---|
| [`IDEAS_TESTED.md`](IDEAS_TESTED.md) | Each idea tried for the policy with guarantees, why, and what happened |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | The main pipeline's experiments: forecasters, Markowitz baselines, rankers |
| [`docs/EXPERIMENTS_POLICY.md`](docs/EXPERIMENTS_POLICY.md) | The policy's experiments, with every number |
| [`docs/REFERENCE.md`](docs/REFERENCE.md) | Output files, the rules against look-ahead, and how the policy keeps its guarantees |
| [`experiments/README.md`](experiments/README.md) | What each result folder is |
| [`src/experiments/README.md`](src/experiments/README.md) | The rankers' experiments and how to rerun them |

## Rules we keep

- Each model family was run on the test years (2021-2023) once, with its comparison written down first
  (`experiments/PREREGISTERED.md` for the policy; section 10.4 of the report for the rankers).
- Numbers from synthetic runs are never reported.
- Every reported number names the result folder it came from.
