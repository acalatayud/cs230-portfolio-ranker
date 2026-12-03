# One portfolio policy for many investors

Each week this code recommends a stock portfolio for several investors with different goals: how much risk they
accept, how much they dislike losses, and a weekly loss limit. The policy is deliberately simple: a GRU forecasts
each stock's risk, everyone holds one shared stock mix, and each investor holds a different share of it in stocks
(the rest in cash). By construction a more cautious investor never holds more of any stock than a less cautious one.

Start with [`final_report.md`](final_report.md) for what we did and found. This README covers the model, what
it is compared with, and how to run the code.

## What is here

| Stage | Data | Where | Status |
|---|---|---|---|
| 1 | 37 large US stocks, prices only | top-level scripts, `experiments/base_model/` | done |
| 2 | 500 and 1000 most traded US stocks (FNSPID); optional FinBERT news and SEC earnings | `src/portfolio_ranker/panel/` | simple policy: development runs pending; v2 (learned ranker): 1-seed previews done |

## The model (stage 2)

```
 daily prices, volume (60 days)
            |
   GRU risk forecaster            next week's volatility per stock (the only trained part)
            |
   one shared stock mix p         cost-aware Markowitz portfolio built with those forecasts (gamma = 9, 10% cap)
            |
   a share x_i per investor       x_i = min(1, rho / gamma_i), lowered for loss aversion; rho = the mix's expected
            |                     excess return / its forecast variance (the Merton share)
   no-trade bands, loss-limit controller
            |
   investor i holds x_i * p, cash 1 - x_i
```

| Part | What it is | Trained parameters |
|---|---|---|
| Risk forecaster | 2-layer GRU (64 units) over 60 days of returns, range and volume, plus a 32-unit layer on weekly stock features; linear output. Predicts next week's volatility. Loss: QLIKE. Refit every January on earlier years only; 3 seeds averaged. | about 40,000 |
| Shared mix | The cost-aware Markowitz portfolio along its own holdings, rescaled to 100% invested (`panel/policy.py: base_path`). | 0 |
| Share per investor | Closed form (`panel/simple.py`). | 0 |
| No-trade bands, controller | 1% on the mix, 2% on the share; the adaptive-conformal loss-limit controller (`model/controller.py`). | 0 |

**Why this model.** The report's development runs found that the learned parts of the earlier "certified ranker
v2" (a stock tilt over 18 features, learned exposure and band heads, news and earnings inputs, a return forecast
behind a skill gate) added nothing measurable: the untrained structure scored as well or better (section 8.6). The
simple policy is that structure written in closed form; `tests/test_panel_simple.py` checks it computes exactly the
same portfolios. The dropped parts remain as ablations (`ranker.ablations`) and as the v2 experiments
(`ranker.ours = "learned"`).

**Two guarantees, by construction:**
- **C1.** A more cautious investor never holds more of any stock than a less cautious one (`w_i = x_i p`, with
  `x_i` non-increasing in risk aversion and loss aversion).
- **C2.** Each investor's loss limit is breached in at most a bounded share of weeks (the controller).

With the return forecast switched on (v2), the skill gate adds **C3**: a return forecast with no skill is ever used
with probability at most 10%.

## What it is compared with

| Method | What it is | Notes |
|---|---|---|
| Cash; SPY + cash | Sanity checks | |
| Markowitz, Ledoit-Wolf risk | Classical optimizer, one run per investor | The starting baseline |
| Markowitz + HAR risk | With a classical volatility forecast | |
| Markowitz + deep risk | With our GRU risk forecast | The strongest baseline, and the one we compare against |
| Markowitz + deep risk + deep returns | Also with our return forecast, with and without the skill gate | |
| DeepPPP | Deep Parametric Portfolio Policies (Simon, Weibels and Zimmermann, 2025): a network tilts an equal-weight portfolio by stock characteristics, trained on the investor's utility, one network per investor | Our reimplementation, not the authors' code. As published it is always fully invested. |
| DeepPPP + cash | The same with a learned cash share | Our extension, added so the comparison is not decided by cash alone |
| DLPO | LSTM portfolio (Zhang, Zohren and Roberts, 2020), trained on the Sharpe ratio | Stage 1 only: it needs a fixed list of stocks |

## Architectures and ideas tested

| Idea | Result | Kept |
|---|---|---|
| Return forecasters: Ridge, gradient-boosted trees, LSTM, ensemble (37 stocks) | No skill on validation | No |
| HAR risk model | Useful: predicts volatility better than trailing volatility | As the reference |
| Ranker with FiLM conditioning and attention, consistency by penalty | Overfits; worse than the baseline for 4 of 8 investors; still violates consistency | No |
| Ranker with consistency by construction (shared mix x share invested) | No violations; ties the baseline | Yes |
| Attention stock mix against a linear one | Attention is better in training, not on later years | Linear |
| Choosing epochs by walk-forward over earlier years, not on one year | Better for 6 of 8 investors; picks 0 to 6 epochs | Yes |
| Starting from a cost-aware Markowitz mix | Weekly turnover from 16% to 4% | Yes |
| 100, 500 and 1000 stocks | 1000 slightly better than 500 | 500 and 1000 |
| GRU risk forecaster | Beats HAR in 9 of 9 years | Yes |
| GRU return forecaster on raw returns | Rank correlation +0.012; hurts Markowitz after costs | Replaced |
| GRU return forecaster on industry-neutral returns, 1 and 4 weeks | Rank correlation +0.019; still does not pay after costs | Yes |
| Skill gate on the return forecast | Mixed: it cut Markowitz's loss from the forecast in two runs and added to it in one; no effect on our policy | As a safeguard |
| Training the policy against leaving it untrained | The untrained structure scores as well or better (+1.8 against +1.2 on 500 stocks) | Reported |
| FinBERT news and earnings as inputs | Improve the risk forecast in 8 of 9 years; do not improve the portfolios | Reported both ways |

Not tested: other forecaster sizes, LSTM or CNN forecasters on the panel, fine-tuning FinBERT, monthly
rebalancing.

## Results so far

1-seed development runs, 2015-01 to 2020-06, 1000 stocks. CE is the risk-adjusted return per investor in % per
year, averaged over seven investors.

| Strategy | Average CE | Consistency violations |
|---|---|---|
| Ours (v2: certified ranker, learned) | +1.6 | 0% |
| Markowitz + deep risk | +0.0 | 94% |
| DeepPPP + cash | -4.4 | 83% |
| DeepPPP as published | -15.0 | 94% |

Ours minus Markowitz + deep risk: +1.6, with a 95% interval of -2.3 to +6.8. That is a tie on average. The clear
gain is for cautious investors: the same return with half the volatility.

The simple policy has one development number so far: it is the "untrained structure" row of the 500-stock, 1-seed
ablation preview (`experiments/v2_preview2_500_ablations/val/`, risk forecasts from the GRU with news and
earnings): +1.8, against +1.2 for the learned v2 ranker and +0.7 for Markowitz + deep risk (difference +1.1,
95% interval -1.3 to +3.8). Its own development runs (`experiments/simple_*`, `scripts/run_simple.sh`) are
pending.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Run stage 1 (about 30 minutes on a laptop)

```bash
python build_dataset.py                                             # download prices, report the splits
python train.py --model_dir experiments/base_model                  # train on data before 2019
python evaluate.py --model_dir experiments/base_model --split val   # backtest on validation
python search_hyperparams.py --parent_dir experiments/deviation_weight \
    --param ranker.certified.deviation_weight --values 0.1 0.5 1.0  # one child experiment per value
python synthesize_results.py --parent_dir experiments --split val   # one table across experiments
```

An experiment is a folder with a `params.json`. To try a change, copy the folder, edit `params.json`, then train
and evaluate. `python -m portfolio_ranker --synthetic` checks that the code runs, with no data, in 30 seconds.

## Run stage 2 (needs the main repo's data; hours)

Run from `cs230-dv/` with the main repo's environment (`../.venv`, which has torch, cvxpy and pyarrow). Data paths
in `params.json` are relative to the data root: `--data_root`, else `$PR_DATA_ROOT`, else `../data/processed` (the
main repo's price panel is `panel/panel_1000.npz` there). On a Mac the forecasters use the Apple GPU
(`--device mps`); with an NVIDIA GPU use `--device cuda`.

Every stage-2 experiment is a folder with a `params.json` (`src/portfolio_ranker/panel/params.py` lists every
field): `"pipeline": "panel_forecast"` for forecasters, `"pipeline": "panel"` for a rolling-origin evaluation.

**1. Risk forecaster** (about 2 hours on a Mac; refit every year through 2023, scored through 2020 only):

```bash
../.venv/bin/python build_forecasts.py --model_dir experiments/forecasters/gru_risk_price --device mps
```

**2. Development runs, 2015 to mid-2020.** For each year: train what needs training on earlier years, decide
that year's weeks. The simple policy needs no training; `train.py` still trains the learned ablation and DeepPPP.

```bash
../.venv/bin/python train.py    --model_dir experiments/simple_500 --workers 6
../.venv/bin/python evaluate.py --model_dir experiments/simple_500 --workers 6
sh scripts/run_simple.sh        # all of it: forecaster, simple_500 (with ablations), simple_1000, the cost check
../.venv/bin/python synthesize_results.py --parent_dir experiments --split val --match avg_CE_pct
```

Each experiment gets `checkpoints/<year>/` (trained models), `metrics_val.json`, and in `val/`: `summary.md`
(start there), `ce_by_goal.csv`, `ce_by_year.csv`, `vs_ours.csv` (ours minus each strategy, with intervals),
`deltas.csv`, `consistency.csv`, `per_goal.csv` and `run.json` (`panel/reporting.py` describes each).
`python -m portfolio_ranker.panel.run --model_dir <dir>` does train + evaluate in one process.

**3. The test years, once.** Fill in and commit `experiments/PREREGISTERED.md`, then `sh scripts/run_test.sh`
(`train.py` / `evaluate.py --split test`; `evaluate.py` refuses a second test run).

**Optional inputs and the v2 runs.** News and earnings features (about 1.5 hours, resumable; about 23 GB of
downloads, and the SEC asks for a contact in the User-Agent):

```bash
curl -fL -C - -o ../data/raw/fnspid/nasdaq_exteral_data.csv \
  https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv
curl -fL -A "research <your-email>" -o ../data/raw/edgar/companyfacts.zip \
  https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip
../.venv/bin/python -m portfolio_ranker.panel.news_build   # FinBERT scores -> data/processed/panel/news.npz
../.venv/bin/python -m portfolio_ranker.panel.earnings     # earnings dates, surprises, industry codes
```

(with `PYTHONPATH=src` and `PYTORCH_ENABLE_MPS_FALLBACK=1`). `sh scripts/run_v2.sh` then reproduces the certified
ranker v2 runs: forecasters with news, earnings and a return model, and `v2_500`, `v2_1000`, `v2_1000_cost25`.

`python -m portfolio_ranker.panel.run --model_dir /tmp/syn --synthetic` checks the code on fake data, with no
downloads.

## Test

```bash
pytest -m "not slow"    # a few minutes
pytest                  # everything, including end-to-end runs and both golden tests
```

The tests that matter most change every price, headline and earnings event after a cutoff date and check that
nothing the model sees on or before that date changes. Two golden tests pin the numbers: `tests/test_golden.py`
(stage 1) and `tests/test_golden_panel.py` (stage 2: the restructured code reproduces the v2 code's outputs, and the
simple policy reproduces the v2 "untrained structure" rows).

## Layout

```
cs230-dv/
├── build_dataset.py, train.py, evaluate.py,       entry points (CS230 layout); train.py and evaluate.py read
│   search_hyperparams.py, synthesize_results.py   the experiment kind from params.json ("pipeline")
├── build_forecasts.py                             stage 2: the GRU forecasters
├── experiments/        one folder per experiment: params.json, metrics_<split>.json, <split>/ result tables
│   ├── forecasters/    stage-2 forecaster experiments
│   ├── simple_*/       the simple policy (ours)
│   ├── v2_*/           the certified ranker v2 runs and previews
│   └── archive/        stage-1 and earlier-protocol runs, produced by earlier commits
├── src/portfolio_ranker/
│   ├── data/           stage 1: data sources, features, splits
│   ├── model/          networks, the loss (investor score), the loss-limit controller
│   ├── training/       training loops, walk-forward selection, early stopping
│   ├── strategies/     every stage-1 portfolio rule behind one interface
│   ├── evaluation/     backtest, metrics, bootstrap
│   ├── panel/          stage 2: config, params, data, forecasters, the simple policy, experiment, reporting
│   ├── cli/            the entry points' code (cli/panel.py: stage 2 behind train.py / evaluate.py)
│   ├── params.py       hyperparameters (what params.json may contain); load_params() reads any kind
│   └── utils.py        seeding, logging, checkpoints, manifests
├── scripts/            run_simple.sh, run_v2.sh, run_test.sh; analysis/; legacy/ (earlier protocol)
└── tests/              unit tests, look-ahead tests, golden/ and golden_panel/ reference outputs
```

## Where to read more

| File | Contents |
|---|---|
| [`final_report.md`](final_report.md) | Datasets, approach, what we tried, results, what worked and what did not |
| [`IDEAS_TESTED.md`](IDEAS_TESTED.md) | Each idea we tried, why, what happened, and how it relates to earlier work |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Every experiment with its numbers |
| [`docs/REFERENCE.md`](docs/REFERENCE.md) | Output files, the rules against look-ahead, and how the ranker keeps its guarantees |
| [`experiments/README.md`](experiments/README.md) | What each result folder is |

## Rules we keep

- The test years (2021-2023) are run once, after `experiments/PREREGISTERED.md` is committed.
- Numbers from synthetic runs are never reported.
- Every reported number names the result folder it came from.
