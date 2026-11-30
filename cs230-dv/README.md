# Certified goal-conditioned portfolio ranker (CS230)

This code downloads the data, builds features and labels, trains the forecasters, the baseline strategies
and our method, the **certified goal-conditioned ranker**, then runs every strategy week by week for every
investor goal and writes the results tables. It uses the milestone's definitions (investors
gamma = 3/9/18/35, the daily-swing investor score, 10% cap, 10 bp cost, splits, federal-funds cash, Markowitz
baselines, block-bootstrap intervals; see the main repo's `src/common.py`) on a 37-stock universe that runs on
a laptop. `src/portfolio_ranker/panel/` runs v2 of the ranker on the main repo's 500/1000-stock FNSPID panel, with
FinBERT news, EDGAR earnings and deep risk/return forecasters (see "v2 on the panel" below and `RUN_ON_PC.md`).

The project follows the CS230 code layout: top-level `build_dataset.py`, `train.py`, `evaluate.py`,
`search_hyperparams.py`, `synthesize_results.py`, and one directory per experiment under `experiments/`
holding its `params.json`, logs, weights and results.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"              # package (incl. torch) + pytest/ruff
# exact versions behind the reported results:
pip install -r requirements-lock.txt && pip install -e . --no-deps
```

Extras: `news` (transformers, for FinBERT scoring), `dev` (pytest, ruff). The top-level scripts also run from a
checkout without installing (they add `src/` to the path).

## Run (CS230 workflow)

Run from this folder (paths are relative to it).

```bash
python build_dataset.py                                    # 1) download + cache prices and FRED, report the splits
python train.py --model_dir experiments/base_model         # 2) train everything on pre-2019 data (~30 min)
python evaluate.py --model_dir experiments/base_model --split val    # 3) backtest on validation
python evaluate.py --model_dir experiments/base_model --split test   # 4) once, at the very end
```

An experiment is a directory with a `params.json` (`experiments/base_model/params.json` is the final
configuration; `{}` gives the defaults). To try a change, copy the directory, edit `params.json`, train and
evaluate it. Every key is documented in `src/portfolio_ranker/params.py`.

```bash
# hyperparameter search: one child experiment per value, chosen on metrics_dev.json
python search_hyperparams.py --parent_dir experiments/deviation_weight \
    --param ranker.certified.deviation_weight --values 0.1 0.5 1.0
# compare experiments: one markdown table of metrics_<split>.json
python synthesize_results.py --parent_dir experiments --split val --match "avg_CE_pct/"
```

Quick checks without writing a `params.json` (flags become one, then train + evaluate run):

```bash
python -m portfolio_ranker --synthetic                      # fake data, no internet (~30 s): the code runs
python -m portfolio_ranker --no-mv --no-lstm                # real data, fast baselines only
python -m portfolio_ranker --ranker --ranker-ablations --published   # same as experiments/base_model
```

Installed console scripts: `pr-build-dataset`, `pr-train`, `pr-evaluate`, `pr-search`, `pr-synthesize`,
`pr-run`; `--help` lists every option. The first real run caches prices (Yahoo Finance) and FRED indicators in
`data/`; delete `data/*.pkl` to download again.

`evaluate.py --split test` refuses to run a second time for the same experiment (`--force` overrides): the
test set is used once. Never report numbers from synthetic runs.

## Test

```bash
pytest                 # 108 tests, ~5 min: leakage, splits, holiday weeks, investor score, bootstrap, portfolio
                       # rules, both rankers' guarantees, the panel pipeline, params, interfaces, golden runs
pytest -m "not slow"   # skip the end-to-end runs
ruff check .           # lint
```

The leakage tests are the important ones: `test_features_do_not_look_ahead` shocks every price after a cutoff
and checks that no feature on or before it changes; others check that splits do not overlap, label windows end
inside their split, and normalization uses training statistics only. Run them after any change to
`data/features.py`.

`tests/test_golden.py` reruns a small synthetic experiment through train → save → load → evaluate and checks
every table against `tests/golden/` (regenerated for the corrected protocol; `tests/golden/SOURCE_COMMIT` says what
changed and why). A change to these numbers must be deliberate: regenerate the files and say why.
`tests/test_panel.py` does the same kind of checks for the panel pipeline (look-ahead shocks on prices, news and
earnings; earnings parsing; C1 on a changing universe; a synthetic end-to-end run).

## Outputs

`train.py` writes into the experiment directory:

| File | Contents |
|---|---|
| `train.log` | everything printed during training |
| `checkpoints/` | one `.pt` per network and seed (state dict + constructor arguments), `index.json` |
| `fitted.joblib` | the fitted return and risk models, SPY ratio and the ranker's evaluation context |
| `ranker_training.csv` | training curves per ranker variant and seed (train / dev loss, dev CE) |
| `ranker_selection.csv` | walk-forward scores of the certified ranker's candidates |
| `metrics_dev.json` | dev rank IC per forecaster, risk model dev scores, ranker dev losses, walk-forward choice |
| `train_run.json` | manifest: params, data and code fingerprints, git commit, package versions, runtime |

`evaluate.py --split <split>` writes `metrics_<split>.json` and `<split>/`:

| File | Contents |
|---|---|
| `forecasters.csv` | return forecasters (target: alpha = next-week return minus that week's universe average): R²_oos vs. zero alpha, weekly rank IC and its t-stat, hit rate, on dev and the eval split |
| `risk_forecasters.csv` | HAR risk model vs. trailing 20-day volatility: volatility rank IC, QLIKE (lower is better), realized/forecast volatility |
| `diagnostics.csv` | every forecaster on train / random train-dev / dev / eval: bias, variance and data-mismatch diagnosis |
| `per_goal.csv` | every strategy × goal: CE return, return, volatility, Sharpe, drawdown, turnover, share invested, each violation type |
| `ce_by_goal.csv` | CE return (%/yr) per strategy and investor (layout of the milestone's Table 3) |
| `deltas.csv` | CE difference vs. the main baseline per investor, with 95% block-bootstrap intervals |
| `vs_ours.csv` | the certified ranker minus every other strategy, same intervals |
| `weekly.csv` | weekly return, score U, turnover and risk of every strategy and investor |
| `summary.csv` | averages over goals |
| `results_table.tex` | rows to paste into the LaTeX results table |
| `run.json` | manifest of the evaluation |

Weights, `fitted.joblib` and logs are not committed (`.gitignore`); `params.json`, metrics and tables are.
Every reported number should cite the manifest it came from: two runs with the same params, data and code
fingerprints give identical tables.

## Optional: news sentiment (FinBERT on FNSPID)

1. Download FNSPID's news file (link in the FNSPID README) into `data/`.
2. Check the column names:
   `python -m portfolio_ranker.data.news --inspect --news data/<file>.csv`
   and pass `--date-col`, `--ticker-col`, `--text-col` if they differ from the defaults.
3. Quick test without FinBERT: `python -m portfolio_ranker.data.news --news data/<file>.csv --mock --max-rows 50000`
4. Real run (a GPU helps a lot): `python -m portfolio_ranker.data.news --news data/<file>.csv`
5. Set `"data": {"use_news": true}` in `params.json` (or `--use-news`) to add "price + news" forecasters.

Every article is moved to the next trading day after its date, so news published after the close can't leak
into that day's features.

## Layout

```
cs230-dv/
├── build_dataset.py, train.py, evaluate.py,          CS230 entry points (thin wrappers around
│   search_hyperparams.py, synthesize_results.py      portfolio_ranker/cli/)
├── experiments/              one directory per experiment: params.json, logs, weights, results (README inside)
├── data/                     downloaded and cached data (not committed)
├── src/portfolio_ranker/
│   ├── config.py             fixed settings: universe, sectors, dates and splits, horizon, costs, weight cap
│   ├── params.py             hyperparameters: ExperimentParams (params.json), CertifiedConfig, RankerConfig
│   ├── goals.py              investor goals (gamma, loss limit, exclusions + plain-language paraphrases)
│   ├── covariance.py         forecast covariance shared by Markowitz, the rankers and the metrics
│   ├── checkpoints.py        save / load a trained experiment
│   ├── utils.py              seeding, logging to train.log, JSON metrics, checkpoints, run manifest
│   ├── data/                 sources (Yahoo Finance, FRED, synthetic), features, splits, the Dataset,
│   │                         weekly policy arrays (weeks.py), FinBERT news (news.py)
│   ├── model/                return forecasters (Forecaster protocol) and HAR risk model; the certified
│   │                         ranker network, its loss-limit controller; the penalty ranker; the published
│   │                         baselines' networks; layers, the differentiable investor score (loss.py), base QP
│   ├── training/             forecaster fitting, weekly arrays, certified ranker training + walk-forward,
│   │                         penalty ranker, published baselines, early stopping
│   ├── strategies/           Strategy protocol + MarketContext, baselines, certified / penalty / published
│   │                         strategies, registry (which strategies an experiment evaluates)
│   ├── evaluation/           backtest, metrics, forecaster scores, paired statistics, reports
│   ├── panel/                v2 on the 500/1000-stock panel: earnings, news, deep forecasters, rolling evaluation
│   └── cli/                  build_dataset, train, evaluate, search_hyperparams, synthesize_results, run
├── scripts/                  turnover_breakdown.py; main_panel/ (earlier panel experiments, §11-13)
├── RUN_ON_PC.md              commands for the GPU machine (downloads, FinBERT, earnings, forecasts, evaluation)
└── tests/                    pytest suite (synthetic data, no internet) and golden outputs
```

Design rules: every portfolio rule implements `strategies.base.Strategy` and every return model
`model.forecasters.Forecaster`, so the backtest and training never special-case one; settings are passed to
constructors (defaults from `config.py`), hyperparameters come from `params.json`; training never sees
validation or test data, and evaluation only loads saved models.

## Leakage safeguards

* Features at a decision date use only data up to that day's close.
* A portfolio is held until the next decision date: 4 trading days in holiday weeks (17% of weeks), not a fixed 5,
  which counted the next week's first day twice and leaked its price move into the next holdings.
* Labels are the next 5 trading days; weeks whose label window crosses a split boundary are dropped.
* Normalization statistics come from the training split only (the LSTM's too, for every split). Within-week
  ranks use only stocks on the same date.
* Splits as in the milestone: train 2010–2017, dev 2018, validation Jan 2019–Jun 2020, test 2021–2023.
  Jul–Dec 2020 is in no split.
* Early stopping, model selection (by dev rank IC) and the IC used to scale forecasts use the chronological
  dev year. The ranker's walk-forward folds are rebuilt from earlier years only (mean return, HAR fit and
  cross-fitting; `WalkForwardParams.strict`). sklearn models are then refit on all weeks before 2019. Validation and test never feed back into
  any choice; `train.py` does not even load them.
* A random 10% of training weeks (the CS230 train-dev set) is held out of training and used only for
  diagnostics: train vs. train-dev error measures variance (overfitting); train-dev vs. dev measures data
  mismatch (regime change). It is optimistic (neighbouring weeks share market conditions), which is why it
  never chooses models.

## How forecasts are used

* **Return models** predict next-week alpha from 11 stock signals ranked within the week (reversal,
  1/3/12-1 month momentum, 20/60-day volatility, beta, max daily return, distance from the 52-week high,
  sector-relative momentum, volume) plus 4 market indicators. Only the ordering of stocks matters to the
  strategies, so predicting the market-wide move adds noise.
* **Risk model**: a HAR-style ridge regression of log next-week realized variance on 5/20/60-day realized
  volatility, market volatility, VIX and beta. It replaces trailing 20-day volatility as `sigma_hat`.
* **Expected returns** for the goal-aware strategies: `r_hat = mu_market + IC × sigma_hat × z`, where z is the
  forecast z-scored within the week and IC is its dev-year rank IC (clipped to [0, 0.10]). A forecaster with no
  dev skill falls back to equal expected returns.
* `Markowitz + HAR risk (main baseline)` uses equal expected returns, so it isolates what the risk model adds;
  `Markowitz + HAR risk + <best> returns` adds the return forecast on top. Every strategy's CE is compared to
  the main baseline with a paired 4-week block bootstrap (`deltas.csv`).

## Metrics

* **Optimizing:** the milestone's investor score per week, `U = Σ_d R_d − γ/2 Σ_d R_d² − c Σ_i |w_i − h_i|`
  (daily portfolio returns over the week, positions drifting), and `CE = 52 × mean(U)` per investor.
* **Satisficing:** goal-violation rate = share of weeks in which the portfolio holds an excluded stock, is
  beyond the goal's loss limit, or (for a stricter goal) takes more ex-ante risk than a looser goal. Ex-ante
  risk is the portfolio's forecast volatility sqrt(w'Σw) (the milestone's V(w)); gaps under 0.01% weekly
  volatility are solver noise.

## Our method: the certified goal-conditioned ranker

Code: network and one-week step `model/certified.py`, controller `model/controller.py`, training and
walk-forward `training/certified.py`, strategy `strategies/certified.py`.

One network serves every investor, and two properties are **guaranteed for the portfolios actually held,
every week, on any market path** (not encouraged by a penalty, and not only on average):

* **(C1) Goal consistency.** If investor a is more cautious than b (same exclusions; risk and loss aversion at
  least as high; weekly loss limit and tolerated breach rate at most as high, `goals.more_cautious`), a never
  holds more of any stock than b, and a's predicted variance is never higher, for any covariance matrix.
* **(C2) Loss limits.** An investor who says "I don't want to lose more than L in a week more than alpha of
  the time" gets a breach rate of at most `alpha + (log(1/L) + eta) / (eta T)` after T weeks, whatever the
  returns.

How (each step keeps the guarantees):

| Step | What it does |
|---|---|
| Shared stock mix `p` | One learned mix per family of investors with the same exclusions: a linear tilt on the stock features over the mix of the **cost-aware** Markowitz portfolio (gamma = 9, run along its own holdings, so it only trades when the gain beats the cost; about 90% of the earlier turnover came from a cost-free mix), capped softmax (`mix_arch="attention"` adds self-attention across stocks). Two-fund separation: every member holds `w_i = x_i * p`. |
| Monotone exposure `e_i` | `min(1, rho * gamma^-a * exp(f - s * kappa))`, with `rho` the Merton ratio of the mix, `a > 0`, `s >= 0`, and `f` (bounded to +-1.5) learned from market data and the risk-miss signal only: non-increasing in risk and loss aversion by construction |
| Risk-miss signal | log(realized / predicted variance) of the Markowitz mix over the past 13 weeks (weeks t-2 and earlier): the optimizer underestimates portfolio risk, more so in turbulent periods, and the recent miss predicts the next one |
| Order-preserving trading | No-trade bands: one on the shared mix, one on exposures with a family-wide width (clipping with a common band keeps the order). Price moves keep members proportional and ordered |
| Loss-limit controller | Adaptive-conformal caps on each investor's exposure, taken in order of caution so the caps keep the order (C1) while bounding breaches (C2) |

Proof sketch. (C1) Exposure is non-increasing in caution; clipping to a band of common width is monotone in
both arguments; a price move maps exposure x to x G / (x G + (1 - x) c), increasing in x, and leaves members
with the same mix; the controller's caps are taken in order of caution. By induction from all-cash,
x_a <= x_b every week, so w_a = (x_a / x_b) w_b. (C2) Summing the updates
theta <- min(0, theta + eta (alpha - breach)) gives breaches <= alpha T + (theta_1 - min theta) / eta, and
theta never falls more than eta below log L, since exposure <= L cannot lose more than L.

Training maximizes the investor score `U` (`model/loss.py`) on 13-week rollouts of the policy's own holdings
(all four training investors share each rollout). The candidate (learned, or learned plus a fixed risk-miss
rule) and the number of epochs are chosen by **walk-forward** over 2014-2018 (train on the years before each
year, score that year from cash; `ranker_selection.csv`; years and candidates in `params.json` under
`ranker.walk_forward`), then the model is trained once on 2005-2018. Training weeks run from 2005 (the
`pretrain` split, so the 2008 crisis is included) to 2017, with out-of-sample (cross-fitted) risk inputs. The
HAR risk model is also fit on 2005-2017; the return models and baselines keep the milestone's 2010-2017
training years.

**What is and is not new.** A literature search (Nov 2026; details and links in EXPERIMENTS.md §18.1) found
prior work on each building block:
- forecasting from FinBERT news sentiment, alone or with earnings and filings (FinBERT-LSTM; earnings-day multimodal
  models; deep RL on 10-K text);
- learned no-trade bands (No-Transaction Band Network, 2021);
- preference-conditioned portfolio policies (DeepPPP 2025; FiLM-conditioned PPO; quantile-targeted policies);
- conformal control of trading risk (Conformal Decision Theory 2023; conformal VaR control 2026);
- learned covariance for minimum-variance portfolios.

It found no portfolio policy whose consistency across investors is guaranteed (existing work measures it after the
fact or encourages it), and no online risk control that is coupled across several investors to keep their order.
Those two guarantees, on executed portfolios, are our contribution. v2 adds deep forecasters of risk and returns
from prices, news and earnings, which feed the guaranteed policy without weakening the guarantees.

### Comparison model: goal-conditioned ranker with consistency by penalty (`model/penalty.py`, `training/penalty.py`)

The same goal-conditioned network without the structure: per-investor targets from a goal-modulated (FiLM)
stock encoder with attention, a learned no-trade band, and a consistency *penalty* on predicted variance. Its
ablations show what each fix of the milestone's ranker contributes (own-holdings rollouts, consistency loss,
trade band).

`"ranker": {"enabled": true}` (or `--ranker`) trains both and adds three investors to every strategy's
evaluation: gamma = 5 and 26 (never seen in training) and a loss-averse gamma = 9 investor (`kappa = 0.1`, as in
the main repo; score `U - kappa * sum_d max(-R_d, 0)`). `"ablations": true` adds, for the certified ranker: no
controller, no bands, cost-free stock mix, early-stopped on 2018, untrained, untrained + risk-miss rule; and for
the penalty-based ranker: trained on base holdings (the milestone's ranker), no consistency loss, no band.
Results add a per-investor `weekly_limit_breach_rate`.

### Published learned-portfolio baselines (`"published": true`; `model/published.py`, `training/published.py`)

Each is reported as published (fully invested) and with a cash option per investor (DeepPPP + cash: the stock mix
times a learned invested share; DLPO + cash: a cash logit, trained on the investor's utility with the investor's
exclusions), so that the comparison is not won by holding cash alone. Training charges turnover against last
week's drifted holdings, as the backtest does.

| Method | Policy | Objective | Investors |
|---|---|---|---|
| DeepPPP (Simon, Weibels & Zimmermann 2025) | equal weight + network tilt on stock characteristics | investor utility U | one model per investor |
| DLPO (Zhang, Zohren & Roberts 2020) | LSTM over 50 days of all stocks' returns -> softmax weights | Sharpe ratio | one portfolio for all |

Same data, splits, costs, 10% cap and dev-year early stopping as our ranker; both are fully invested in
stocks, as in the papers.

### On the main repo's 500-stock panel (`scripts/main_panel/`)

Runs the certified ranker on the FNSPID 500-stock panel with the main repo's features, backtest and block
bootstrap, against `ranker_v0`, the equal-returns plug-in Markowitz and DeepPPP. Run from the main repo root:
`PYTHONPATH=src:cs230-dv/src .venv/bin/python cs230-dv/scripts/main_panel/run_on_main_panel.py OUT_DIR`
(see `scripts/main_panel/README.md`).

## v2 on the panel: news, earnings and deep forecasters (`src/portfolio_ranker/panel/`)

| Module | Contents |
|---|---|
| `data.py` | the main repo's `panel.npz` / `panel_1000.npz`; holding until the next decision; cash rate known at the decision; alignment of other arrays by ticker name |
| `earnings.py` | earnings-announcement dates (8-K item 2.02) and SUE (XBRL EPS) from SEC EDGAR, point in time |
| `features.py` | price, FinBERT news and earnings features of each week; market features standardized with earlier years only |
| `forecast.py` | deep risk (QLIKE) and return (IC loss) forecasters, GRU over 60 days + static features, refit every year; HAR reference |
| `baselines.py`, `backtest.py` | cost-aware Markowitz (Ledoit-Wolf / HAR / deep risk, + deep returns), SPY + cash; backtest, bootstrap, Holm, consistency |
| `policy.py` | the certified ranker (same network and guarantees) and DeepPPP on a universe that changes weekly |
| `run.py` | rolling-origin evaluation: 2015-2020 for development, 2021-2023 once for the test |

`RUN_ON_PC.md` lists every command with estimated runtimes; `experiments/PREREGISTERED.md` is filled in before the
test run. Quick check without data: `python -m portfolio_ranker.panel.run /tmp/syn --synthetic --seeds 1`.

## Adding your own strategy

Write a class that implements `strategies.base.Strategy`: `name`, `goal_aware` and
`weights(pred, current, goal, ctx: MarketContext)` returning a `pd.Series` of weights (including `"CASH"`).
Add it to `build_strategies` in `strategies/registry.py` (with a params switch if it is optional), and a test
in `tests/test_strategies.py` that its weights are valid for every goal. A new return model implements
`model.forecasters.Forecaster` and goes in `training/forecasters.return_models`.
`goals.goal_texts(goal)` gives the plain-language descriptions to encode.

## Next steps

* Run v2 on real data (`RUN_ON_PC.md`), then the 2021–2023 test set once, for both pipelines.
* Extend the data to 2024–2026 and test once on that period.
* An exclusion (ESG) investor on the panel needs sector tags (EDGAR SIC codes are in the ticker map).
