# Experiments behind section 10 of the final report

Rankers that correct the main Markowitz baseline (`plugin_gru_news_risk`), fitted on walk-forward folds, and the
scripts that produce the numbers and figures of section 10 of `final_report.md`. Run everything from the project
root with `.venv/bin/python`. Earlier experiments are in `EXPERIMENTS.md`.

## What is here

| File | What it does |
|---|---|
| `folds.py` | Walk-forward folds: the pipeline repeated on earlier dates, with the risk forecaster refitted on each fold's past |
| `features.py` | Inputs of the rankers, including the baseline's risk miss (realized over forecast variance of its own portfolio) |
| `core.py`, `models.py`, `families/seq.py` | The portfolio wrapper, the training loop and the scoring; the networks and exposure rules; the sequence encoders |
| `configs.json`, `run.py` | The configurations behind the report and the script that fits them on every fold and seed |
| `aggregate.py`, `combined.py`, `significance.py` | One row per experiment; the fourteen fold years joined; the search-wide test |
| `backtest.py`, `backtest_wf.py`, `unseen.py` | Own-holdings backtests on 2018-2020, on the fold years, and for investors not seen in training |
| `compare_certified.py`, `shown.json` | The rankers and the Markowitz references on the certified pipeline's development weeks and investors |
| `testrun.py`, `testrun_first_rankers.py` | The test run on 2021-2023, and the rankers of `EXPERIMENTS.md` on the same weeks |
| `report_numbers.py`, `make_figures.py`, `build_report.py`, `report_section10.md` | Tables (`data/processed/results/report_*.csv`), figures 7-9, and the report itself |

## How a ranker is built

A ranker takes the baseline portfolio `x` of one investor and returns
`w = (share in stocks) x softmax(log x + B tanh(c / B))`, then multiplies the share in stocks by `k` in
[0.05, 1.5], then applies the 10% cap. A *scorer* gives `c` (one number per stock) and an *exposure rule* gives
`log k`. Both are zero before training, so an untrained ranker is the baseline. The loss is minus the realized
weekly utility of the investors (gamma = 3, 9, 18, 35; `kappa: 0.1` adds the loss-averse penalty).

## Folds

| Fold | Train | Dev | Held out |
|---|---|---|---|
| f2014 ... f2017 | 2010 to two years before | the year before | 2014 ... 2017 |
| real | 2010-2017 | 2018 | 2019-01 to 2020-06 (validation); 2021-01 to 2023-11 (test) |
| x2005 ... x2013 | 2001 to two years before | the year before | 2005 ... 2013 (extended price history, `data/processed/ext`) |

Configurations were chosen on the held-out years of the folds (2014-2018, later 2005-2018). The validation period
was kept for confirmation and the test years for one run, with the list of rankers fixed beforehand.

## Reproducing section 10

```bash
.venv/bin/python src/experiments/folds.py all                     # folds: forecasts, baseline paths, inputs
.venv/bin/python src/experiments/run.py                           # fit the configurations of configs.json
.venv/bin/python src/experiments/aggregate.py                     # results.csv
.venv/bin/python src/experiments/backtest.py ID ...               # own holdings, 2018 and 2019-2020H1
.venv/bin/python src/experiments/backtest_wf.py ID ...            # own holdings, fold years
.venv/bin/python src/experiments/compare_certified.py build-unseen && .venv/bin/python src/experiments/compare_certified.py fit
.venv/bin/python src/experiments/compare_certified.py run         # the shared development weeks
.venv/bin/python src/experiments/testrun.py prepare && .venv/bin/python src/experiments/testrun.py run
.venv/bin/python src/experiments/testrun.py run-orig && .venv/bin/python src/experiments/testrun_first_rankers.py
.venv/bin/python src/experiments/report_numbers.py && .venv/bin/python src/experiments/make_figures.py
.venv/bin/python src/experiments/build_report.py                  # final_report.md
```

The comparison with the certified pipeline needs that pipeline's forecasts and weekly results on our machine. We
built them with its own code (branch `dv/experiments`, `cs230-dv/src/portfolio_ranker/panel`): the 1000-stock
panel (`src/build_panel.py` with `N = 1000`), its `earnings` module, its `forecast` module for each year from 2012,
and its `run` module with `--top-n 500 --ablations`; the outputs are expected under `data/processed/dv/`.
