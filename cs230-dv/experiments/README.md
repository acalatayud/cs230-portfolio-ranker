# Experiments

One directory per experiment, defined by its `params.json` (CS230 layout). Its `"pipeline"` key says what kind it
is (`src/portfolio_ranker/params.py`):

- **Stage 1** (no key, 37 stocks):
  - `train.py --model_dir <dir>` writes `train.log`, `checkpoints/`, `fitted.joblib` and `metrics_dev.json`.
  - `evaluate.py --model_dir <dir> --split val` writes `<dir>/val/*.csv` and `metrics_val.json`.
- **Stage 2, `"pipeline": "panel"`** (500/1000-stock panel, rolling origin):
  - `train.py --model_dir <dir> [--split val|test]` trains whatever needs training for each evaluation year on the
    earlier years. It writes `checkpoints/<year>/`, `<split>/ranker_choices.csv` and `train_<split>.log`.
  - `evaluate.py --model_dir <dir> [--split val|test]` writes `<split>/summary.md`, the tables listed in
    `panel/reporting.py`, `<split>/run.json` and `metrics_<split>.json`.
- **Stage 2, `"pipeline": "panel_forecast"`**:
  - `build_forecasts.py --model_dir <dir>` writes the forecast file under the data root.
  - It also writes `forecast_training.csv`, `forecast_scores.csv` and `checkpoints/<year>/` in `<dir>`.

Weights, logs and `weekly.csv.gz` are not committed (see `.gitignore`). `python synthesize_results.py --parent_dir
experiments --split val` puts every experiment's `metrics_val.json` in one table.

## Stage 2: the simple policy (ours)

The GRU risk forecast feeds one shared cost-aware Markowitz mix, and each investor gets a Merton share of it
(`panel/simple.py`).

| Directory | What it is | How to produce it |
|---|---|---|
| `forecasters/gru_risk_price/` | GRU risk forecaster on prices, 3 seeds, refit yearly → `forecasts/deep_risk_price.npz` | `build_forecasts.py` (`scripts/run_simple.sh`) |
| `simple_500/` | 500 stocks with the ablations: HAR or Ledoit-Wolf risk, no bands, no controller, the learned v2 ranker; plus DeepPPP | `train.py` + `evaluate.py` (`scripts/run_simple.sh`) |
| `simple_1000/` | 1000 stocks | same |
| `simple_1000_cost25/` | 1000 stocks, 25 bp cost beyond the 500 most traded | same |
| `simple_500_news_risk/` | 500 stocks, with risk forecasts from the GRU that also reads news and earnings | same; needs `forecasters/deep_price_news_earn` |

## Stage 2: the certified ranker v2 (`ranker.ours = "learned"`)

| Directory | What it is | How to produce it |
|---|---|---|
| `forecasters/deep_price_news_earn/` | GRU risk and return forecasters with news and earnings, 3 seeds | `build_forecasts.py` (`scripts/run_v2.sh`) |
| `forecasters/deep_price/` | the same on prices only | same |
| `forecasters/preview2_news_earn/`, `preview2_price/` | 1-seed forecasters of the previews, through 2020 | `build_forecasts.py` |
| `v2_500/`, `v2_1000/`, `v2_1000_cost25/` | final v2 development runs, 3 seeds. The `val/` results were produced as `v2_dev_*` by the pre-restructuring scripts. | `scripts/run_v2.sh` |
| `v2_preview2_1000/` | v2 preview, 1 seed: second return forecaster and the skill gate (EXPERIMENTS.md §18.7) | `train.py` + `evaluate.py` |
| `v2_preview2_1000_price/` | the same without news and earnings (price-only forecaster, ranker and DeepPPP) | same |
| `v2_preview2_500_ablations/` | 500 stocks, 1 seed, with the v2 ablations. Its "untrained structure" row is the simple policy. | same |
| `v2_preview_500/`, `v2_preview_1000/` | first v2 previews: first return forecaster, no skill gate (EXPERIMENTS.md §18.6) | no: earlier code (see `val/run.json`, field `git_commit`) |

The preview runs differ from the final ones only in seeds (1 instead of 3) and in the forecast file they read.

## Stage 1 (37 stocks)

| Directory | What it is | Reproducible with today's code |
|---|---|---|
| `base_model/` | the final configuration (certified ranker, ablations, published baselines) | yes: `python train.py --model_dir experiments/base_model` |
| `05_vs_papers/` | run 05: the reported 37-stock results (EXPERIMENTS.md §10, §12) | yes: same `params.json` as `base_model/` |
| `archive/01_certified_first/` … `archive/04_cost_aware_mix/` | earlier runs (EXPERIMENTS.md §6–§10) | no: produced by earlier commits (see each `run.json`, field `git_commit`) |
| `archive/panel_500/`, `archive/size_study/` | 500-stock panel and 100/500/1000 size study (earlier protocol) | `scripts/legacy/main_panel/` (needs the main repo) |

`final_report.md` summarizes all of them. Two golden tests check that the restructured pipelines reproduce the
pre-restructuring outputs exactly: `tests/test_golden.py` (stage 1) and `tests/test_golden_panel.py` (stage 2).
