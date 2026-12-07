# Experiments

One directory per experiment. `params.json` defines it; `train.py --model_dir <dir>` writes
`train.log`, `checkpoints/`, `fitted.joblib`, `metrics_dev.json`; `evaluate.py --model_dir <dir> --split val`
writes `<dir>/val/*.csv` and `metrics_val.json`. Weights and logs are not committed (see `.gitignore`).

The 500 and 1000-stock folders (`v2_dev_*`, `v2_test_*`, `prices_only_*`) have `"pipeline": "panel"` in their
`params.json`. For them `train.py` trains the GRU forecasters, and `evaluate.py --model_dir <dir> --split val`
(or `--split test`) writes the result tables into `<dir>` itself; `run.json` records the run.

| Directory | What it is | Reproducible with today's code |
|---|---|---|
| `base_model/` | the final configuration (certified ranker, ablations, published baselines) | yes: `python train.py --model_dir experiments/base_model` |
| `05_vs_papers/` | run 05: the reported 37-stock results (docs/EXPERIMENTS_POLICY.md §10, §12) | yes: same `params.json` as `base_model/` |
| `01_certified_first/` … `04_cost_aware_mix/` | earlier runs (docs/EXPERIMENTS_POLICY.md §6–§10) | no: produced by earlier commits (see each `run.json`, field `git_commit`) |
| `panel_500/`, `size_study/` | 500-stock panel and 100/500/1000 size study (earlier protocol) | `scripts/main_panel/` (needs the main repo) |
| `v2_preview_500/`, `v2_preview_1000/` | v2 development previews, 2015-2020, 1 seed: first return forecaster, no skill gate (docs/EXPERIMENTS_POLICY.md §18.6) | `python -m portfolio_ranker.panel.run`; each `run.json` holds the arguments |
| `v2_preview2_1000/` | v2 preview, 1 seed: second return forecaster and the skill gate (docs/EXPERIMENTS_POLICY.md §18.7) | same |
| `v2_preview2_1000_price/` | the same without news and earnings (price-only forecaster, ranker and DeepPPP) | same |
| `v2_preview2_500_ablations/` | 500 stocks, 1 seed, with the ranker ablations | same, with `--ablations` |
| `v2_dev_500/`, `v2_dev_1000/`, `v2_dev_1000_cost25/` | v2 final development runs, 2015-2020, 3 seeds, with ablations; the last with 25 bp cost beyond the top 500 (docs/EXPERIMENTS_POLICY.md §18.9) | `scripts/run_final_dev.sh` |
| `v2_test_500/`, `v2_test_1000/` | v2 on 2021-2023, 3 seeds, with ablations; run once after `PREREGISTERED.md` was committed (docs/EXPERIMENTS_POLICY.md §18.10) | `scripts/run_test.sh`; do not rerun |
| `prices_only_dev_500/`, `prices_only_test_500/` | the full system on forecasts trained on prices only (no news, no earnings), 500 stocks, 3 seeds, with ablations, without DeepPPP. Run after the test results were seen; not part of the pre-registered comparison | `scripts/run_prices_only.sh` |

The preview runs differ from the final ones only in seeds (1 instead of 3) and in the forecast file they read.
`docs/EXPERIMENTS_POLICY.md` has the numbers of all of them.

The restructured pipeline reproduces the pre-restructuring outputs exactly (`tests/test_golden.py`).
