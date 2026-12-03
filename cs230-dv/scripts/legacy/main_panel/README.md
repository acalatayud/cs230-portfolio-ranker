# Experiments on the main repo's 500-stock FNSPID panel (earlier protocol)

These produced EXPERIMENTS.md §11-§13 and are kept to reproduce them. They inherit the main repo's fixed 5-day
holding period, next-week cash rate and early stopping on 2018. **v2** (news, earnings, deep forecasters, corrected
backtest, rolling-origin evaluation) is `src/portfolio_ranker/panel/`; see the README.

These scripts reuse the main repository's data, backtest and baselines (its `src/common.py`, `baselines.py`,
`ranker.py`) with this package's certified ranker, so they run from the **main repo root** with both source
trees on the path:

    PYTHONPATH=src:cs230-dv/src .venv/bin/python cs230-dv/scripts/legacy/main_panel/run_on_main_panel.py OUT_DIR [--top-n 100]

| Script | What it does | Results |
|---|---|---|
| `run_on_main_panel.py` | certified ranker vs equal-returns Markowitz vs DeepPPP on the panel, paired tests, consistency | `experiments/archive/panel_500/`, `experiments/archive/size_study/` |
| `build_panel_n.py` | rebuild the panel with a different universe size (e.g. 1000) without touching the main repo's files | `panel_1000.npz` |
| `run_main_ranker_cpu.py` | the main repo's `ranker_v0`, unchanged, on CPU | `experiments/archive/panel_500/ranker_v0_*` |
| `audit_main_ranker_cap.py` | how often `ranker_v0` exceeded the 10% cap at evaluation | EXPERIMENTS.md §7 |
