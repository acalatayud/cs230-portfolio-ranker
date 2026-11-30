# CS230 baselines for goal-conditioned portfolio ranking (combined pipeline)

This code downloads the data, builds features and labels, trains the baseline
forecasters, runs the baseline strategies week by week for every investor goal,
and writes the results tables. It uses the milestone's definitions (investors
gamma = 3/9/18/35, the daily-swing investor score, 10% cap, 10 bp cost, splits,
federal-funds cash, Markowitz baselines, block-bootstrap intervals; see the
ranker repo's `src/common.py`) on a small 37-stock universe that runs on a laptop.

It also contains our method, the **goal-conditioned ranker** (`--ranker`, see
below), evaluated in the same backtest as every baseline.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[lstm,dev]"         # package + LSTM (torch) + pytest/ruff
# exact versions behind the reported results:
pip install -r requirements-lock.txt && pip install -e . --no-deps
```

Extras: `lstm` (torch, for the LSTM baseline; skipped automatically without it),
`news` (transformers, for FinBERT scoring), `dev` (pytest, ruff).

## Run

Run from this folder (data and results paths are relative to it, or pass
`--data-dir` / `--results-dir`):

```bash
python -m cs230_baselines --synthetic        # 1) check everything runs (fake data, ~35 s)
python -m cs230_baselines                    # 2) real data, evaluated on the validation split (~35 s)
python -m cs230_baselines --no-mv --no-lstm  #    faster: skip the Markowitz and LSTM baselines
python -m cs230_baselines --ranker           # 4) + our ranker (3 seeds) and the extra investors
python -m cs230_baselines --ranker --ranker-ablations   # + one ablation per ranker component
python -m cs230_baselines --ranker --published           # + published learned portfolios
python -m cs230_baselines --split test       # 3) only at the very end, once
```

`cs230-baselines` is the same command once installed; `--help` lists every option.
The first real run downloads prices (Yahoo Finance) and FRED indicators and caches
them in `data/`. Delete `data/*.pkl` to download again.

## Test

```bash
pytest                 # 33 tests, ~30 s: leakage, splits, investor score, bootstrap, portfolio rules, ranker, smoke runs
pytest -m "not slow"   # skip the end-to-end run
ruff check src tests   # lint
```

The leakage tests are the important ones: `test_features_do_not_look_ahead`
shocks every price after a cutoff and checks that no feature on or before it
changes; others check that splits do not overlap, label windows end inside
their split, and normalization uses training statistics only. Run them after
any change to `features.py`.

Results go to `results/<split>/`:

| File | Contents |
|---|---|
| `forecasters.csv` | return forecasters (target: alpha = next-week return minus that week's universe average): R²_oos vs. zero alpha, weekly rank IC and its t-stat, hit rate, on dev and the eval split |
| `risk_forecasters.csv` | HAR risk model vs. trailing 20-day volatility: volatility rank IC, QLIKE (lower is better), realized/forecast volatility |
| `diagnostics.csv` | every forecaster on train / random train-dev / dev / eval: bias, variance and data-mismatch diagnosis |
| `per_goal.csv` | every strategy × goal: CE return, return, volatility, Sharpe, drawdown, turnover, share invested, each violation type |
| `ranker_training.csv`, `ranker/*.pt` | (`--ranker`) training curves per variant and seed; the trained networks |
| `ce_by_goal.csv` | CE return (%/yr) per strategy and investor (layout of the milestone's Table 3) |
| `deltas.csv` | CE difference vs. the main baseline per investor, with 95% block-bootstrap intervals |
| `summary.csv` | averages over goals |
| `results_table.tex` | rows to paste into the LaTeX results table |
| `run.json` | manifest: command, arguments, all config values, data and code fingerprints, git commit (if tracked), package versions, runtime |

Every reported number should cite the `run.json` it came from: two runs with
the same data and code fingerprints give identical tables.

Never report numbers from `--synthetic` runs. They only show the code works.

## Optional: news sentiment (FinBERT on FNSPID)

1. Download FNSPID's news file (link in the FNSPID README) into `data/`.
2. Check the column names:
   `python -m cs230_baselines.news_sentiment --inspect --news data/<file>.csv`
   and pass `--date-col`, `--ticker-col`, `--text-col` if they differ from the defaults.
3. Quick test without FinBERT: `python -m cs230_baselines.news_sentiment --news data/<file>.csv --mock --max-rows 50000`
4. Real run (a GPU helps a lot): `python -m cs230_baselines.news_sentiment --news data/<file>.csv`
5. `python -m cs230_baselines --use-news` adds "price + news" forecasters.

Every article is moved to the next trading day after its date, so news published
after the close can't leak into that day's features.

## Layout

```
cs230-dv/
├── pyproject.toml            package metadata, dependencies, pytest and ruff settings
├── requirements-lock.txt     exact versions behind the reported results
├── src/cs230_baselines/
│   ├── config.py             universe, sectors, dates and splits, horizon, costs, weight cap
│   ├── goals.py              investor goals (gamma, loss limit, exclusions + plain-language paraphrases)
│   ├── data.py               download and cache Yahoo Finance and FRED data; synthetic market for tests
│   ├── features.py           features, labels (alpha, realized variance), splits incl. random train-dev,
│   │                         cash rate, within-week ranks, train-only normalization, LSTM windows
│   ├── models/
│   │   ├── returns.py        zero, Ridge, GBT, LSTM (3 seeds), ensemble; forecasts -> expected returns
│   │   └── risk.py           HAR risk model
│   ├── covariance.py         forecast covariance shared by Markowitz, the ranker and the metrics
│   ├── ranker/               OUR METHOD: base portfolio, network, rollout training, strategy wrapper
│   ├── strategies.py         cash, buy-and-hold, SPY + cash, top-k dropout, rule-based ranker, Markowitz variants
│   ├── backtest.py           weekly simulation: drift within the week, costs, daily cash, investor score U
│   ├── evaluation.py         forecast metrics, portfolio metrics per goal, block bootstrap
│   ├── pipeline.py           the experiment as named steps (data -> models -> strategies -> backtest -> compare)
│   ├── reporting.py          result tables, LaTeX rows, headline log
│   ├── cli.py                command line entry point (python -m cs230_baselines)
│   ├── utils.py              seeding, logging, run manifest
│   └── news_sentiment.py     optional FinBERT scoring of FNSPID news
└── tests/                    pytest suite (synthetic data, no internet)
```

## Leakage safeguards

* Features at a decision date use only data up to that day's close.
* Labels are the next 5 trading days; weeks whose label window crosses a split
  boundary are dropped.
* Normalization statistics come from the training split only (the LSTM's too,
  for every split). Within-week ranks use only stocks on the same date.
* Splits as in the milestone: train 2010–2017, dev 2018, validation Jan 2019–Jun 2020, test 2021–2023.
  Jul–Dec 2020 is in no split.
* Early stopping, model selection (by dev rank IC) and the IC used to scale
  forecasts use the chronological dev year. sklearn models are then refit on all
  weeks before 2019. Validation and test never feed back into any choice.
* A random 10% of training weeks (the CS230 train-dev set) is held out of
  training and used only for diagnostics: train vs. train-dev error measures
  variance (overfitting); train-dev vs. dev measures data mismatch (regime
  change). It is optimistic (neighbouring weeks share market conditions), which
  is why it never chooses models.

## How forecasts are used

* **Return models** predict next-week alpha from 11 stock signals ranked within
  the week (reversal, 1/3/12-1 month momentum, 20/60-day volatility, beta,
  max daily return, distance from the 52-week high, sector-relative momentum,
  volume) plus 4 market indicators. Only the ordering of stocks matters to the
  strategies, so predicting the market-wide move adds noise.
* **Risk model**: a HAR-style ridge regression of log next-week realized variance
  on 5/20/60-day realized volatility, market volatility, VIX and beta. It
  replaces trailing 20-day volatility as `sigma_hat`.
* **Expected returns** for the goal-aware strategies:
  `r_hat = mu_market + IC × sigma_hat × z`, where z is the forecast z-scored
  within the week and IC is its dev-year rank IC (clipped to [0, 0.10]). A
  forecaster with no dev skill falls back to equal expected returns.
* `Markowitz + HAR risk (main baseline)` uses equal expected returns, so it
  isolates what the risk model adds; `Markowitz + HAR risk + <best> returns`
  adds the return forecast on top. Every strategy's CE is compared to the main
  baseline with a paired 4-week block bootstrap (`deltas.csv`).

## Metrics

* **Optimizing:** the milestone's investor score per week,
  `U = Σ_d R_d − γ/2 Σ_d R_d² − c Σ_i |w_i − h_i|` (daily portfolio returns over
  the week, positions drifting), and `CE = 52 × mean(U)` per investor.
* **Satisficing:** goal-violation rate = share of weeks in which the portfolio
  holds an excluded stock, is beyond the goal's loss limit, or (for a stricter
  goal) takes more ex-ante risk than a looser goal. Ex-ante risk is the
  portfolio's forecast volatility sqrt(w'Σw) (the milestone's V(w)); gaps under
  0.01% weekly volatility are solver noise.

## Our method: the certified goal-conditioned ranker (`src/cs230_baselines/ranker/certified.py`)

One network serves every investor, and two properties are **guaranteed for the
portfolios actually held, every week, on any market path** (not encouraged by
a penalty, and not only on average):

* **(C1) Goal consistency.** If investor a is more cautious than b (same
  exclusions; risk and loss aversion at least as high; weekly loss limit and
  tolerated breach rate at most as high, `goals.more_cautious`), a never holds
  more of any stock than b, and a's predicted variance is never higher, for any
  covariance matrix.
* **(C2) Loss limits.** An investor who says "I don't want to lose more than
  L in a week more than alpha of the time" gets a breach rate of at most
  `alpha + (log(1/L) + eta) / (eta T)` after T weeks, whatever the returns.

How (each step keeps the guarantees):

| Step | What it does |
|---|---|
| Shared stock mix `p` | One learned mix per family of investors with the same exclusions: a linear tilt on the stock features over the mix of the **cost-aware** Markowitz portfolio (gamma = 9, run along its own holdings, so it only trades when the gain beats the cost; about 90% of the earlier turnover came from a cost-free mix), capped softmax (`mix_arch="attention"` adds self-attention across stocks). Two-fund separation: every member holds `w_i = x_i * p`. |
| Monotone exposure `e_i` | `min(1, rho * gamma^-a * exp(f - s * kappa))`, with `rho` the Merton ratio of the mix, `a > 0`, `s >= 0`, and `f` (bounded to +-1.5) learned from market data and the risk-miss signal only: non-increasing in risk and loss aversion by construction |
| Risk-miss signal | log(realized / predicted variance) of the Markowitz mix over the past 13 weeks (weeks t-2 and earlier): the optimizer underestimates portfolio risk, more so in turbulent periods, and the recent miss predicts the next one |
| Order-preserving trading | No-trade bands: one on the shared mix, one on exposures with a family-wide width (clipping with a common band keeps the order). Price moves keep members proportional and ordered |
| Loss-limit controller | Adaptive-conformal caps on each investor's exposure, taken in order of caution so the caps keep the order (C1) while bounding breaches (C2) |

Proof sketch. (C1) Exposure is non-increasing in caution; clipping to a
band of common width is monotone in both arguments; a price move maps exposure
x to x G / (x G + (1 - x) c), increasing in x, and leaves members with the same
mix; the controller's caps are taken in order of caution. By induction from
all-cash, x_a <= x_b every week, so w_a = (x_a / x_b) w_b. (C2) Summing the
updates theta <- min(0, theta + eta (alpha - breach)) gives
breaches <= alpha T + (theta_1 - min theta) / eta, and theta never falls more
than eta below log L, since exposure <= L cannot lose more than L.

Training maximizes the investor score `U` on 13-week rollouts of the
policy's own holdings (all four training investors share each rollout).
The candidate (learned, or learned plus a fixed risk-miss rule) and the number
of epochs are chosen by **walk-forward** over 2014-2018 (train on the years
before each year, score that year from cash; `ranker_selection.csv`), then the
model is trained once on 2005-2018. Training weeks run from 2005 (the `pretrain`
split, so the 2008 crisis is included) to 2017, with out-of-sample
(cross-fitted) risk inputs. The HAR risk model is also fit on 2005-2017; the
return models and baselines keep the milestone's 2010-2017 training years.

**What is and is not new.** A literature search (Nov 2026) found prior work on
each building block: learned no-trade bands (No-Transaction Band Network,
2021), preference-conditioned portfolio policies (FiLM-conditioned RL,
hypernetworks over risk aversion, 2026), conformal control of trading risk
(Conformal Decision Theory, 2023) and nested online conformal prediction
(2026). It found no portfolio policy whose consistency across investors is
guaranteed (existing work measures it after the fact or encourages it), and no
online risk control that is coupled across several investors to keep their
order. Those two guarantees, on executed portfolios, are our contribution.

### Comparison model: goal-conditioned ranker with consistency by penalty (`ranker/train.py`)

The same goal-conditioned network without the structure: per-investor
targets from a goal-modulated (FiLM) stock encoder with attention, a learned
no-trade band, and a consistency *penalty* on predicted variance. Its
ablations show what each fix of the milestone's ranker contributes (own-holdings
rollouts, consistency loss, trade band).

`--ranker` trains both and adds three investors to every strategy's
evaluation: gamma = 5 and 26 (never seen in training) and a loss-averse
gamma = 9 investor (`kappa = 0.1`, as in the main repo; score
`U - kappa * sum_d max(-R_d, 0)`). `--ranker-ablations` adds, for the certified
ranker: no controller, no bands, untrained (base mix, Merton exposure), no
risk-miss input, attention stock mix, and trained on 2010-2017 only; and for the
penalty-based ranker: trained on base holdings (the milestone's ranker), no
consistency loss, no band. Results add a per-investor
`weekly_limit_breach_rate`.

### Published learned-portfolio baselines (`--published`, `published.py`)

| Method | Policy | Objective | Investors |
|---|---|---|---|
| DeepPPP (Simon, Weibels & Zimmermann 2025) | equal weight + network tilt on stock characteristics | investor utility U | one model per investor |
| DLPO (Zhang, Zohren & Roberts 2020) | LSTM over 50 days of all stocks' returns -> softmax weights | Sharpe ratio | one portfolio for all |

Same data, splits, costs, 10% cap and dev-year early stopping as our ranker;
both are fully invested in stocks, as in the papers.

### On the main repo's 500-stock panel (`scripts/run_on_main_panel.py`)

Runs the certified ranker on the FNSPID 500-stock panel with the main repo's
features, backtest and block bootstrap, against `ranker_v0` and the
equal-returns plug-in Markowitz. Run from the main repo root:
`PYTHONPATH=src:cs230-dv/src .venv/bin/python cs230-dv/scripts/run_on_main_panel.py OUT_DIR`.

## Adding your own strategy

Write a class with `name`, `goal_aware = True` and
`weights(pred, current, goal, ctx)` returning a `pd.Series` of weights
(including `"CASH"`), then add it to `build_strategies` in `pipeline.py`. Add a
test in `tests/test_strategies.py` that its weights are valid for every goal.
`goals.goal_texts(goal)` gives the plain-language descriptions to encode.

## Next steps

* Expand `UNIVERSE` in `config.py` (e.g. all FNSPID companies).
* Add EDGAR quarterly reports as features (carried forward from filing date).
* Use the HAR risk model as a reference row in the ranker repo's risk-model
  table, next to past 60-day volatility.
* Validate on several windows (e.g. 2015–2020, one year each), not only the
  77 validation weeks.
* Optionally run the official Qlib benchmarks and FNSPID's `dataset_test` code
  for direct comparisons with published implementations.
