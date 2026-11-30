# Experiments

One directory per experiment (CS230 layout). `params.json` defines it; `train.py --model_dir <dir>` writes
`train.log`, `checkpoints/`, `fitted.joblib`, `metrics_dev.json`; `evaluate.py --model_dir <dir> --split val`
writes `<dir>/val/*.csv` and `metrics_val.json`. Weights and logs are not committed (see `.gitignore`).

| Directory | What it is | Reproducible with today's code |
|---|---|---|
| `base_model/` | the final configuration (certified ranker, ablations, published baselines) | yes: `python train.py --model_dir experiments/base_model` |
| `05_vs_papers/` | run 05: the reported 37-stock results (EXPERIMENTS.md §10, §12) | yes: same `params.json` as `base_model/` |
| `01_certified_first/` … `04_cost_aware_mix/` | earlier runs (EXPERIMENTS.md §6–§10) | no: produced by earlier commits (see each `run.json`, field `git_commit`) |
| `panel_500/`, `size_study/` | 500-stock panel and 100/500/1000 size study (earlier protocol) | `scripts/main_panel/` (needs the main repo) |
| `v2_dev_500/`, `v2_dev_1000/`, `v2_dev_1000_cost25/` | v2 rolling-origin development runs, 2015-2020 (to be produced) | `RUN_ON_PC.md` §5 |
| `v2_test_500/`, `v2_test_1000/` | v2 on 2021-2023, once, after `PREREGISTERED.md` is committed | `RUN_ON_PC.md` §6 |

The restructured pipeline reproduces the pre-restructuring outputs exactly (`tests/test_golden.py`).
