# Reference

Details that used to be in the README: output files, the rules against look-ahead, and how the ranker works.

## Output files (stage 1)

`train.py` writes into the experiment folder:

| File | Contents |
|---|---|
| `train.log` | Everything printed during training |
| `checkpoints/` | One `.pt` per network and seed, and `index.json` |
| `fitted.joblib` | The fitted return and risk models |
| `ranker_training.csv` | Training curves per ranker variant and seed |
| `ranker_selection.csv` | Walk-forward scores of the ranker's candidates |
| `metrics_dev.json` | Dev scores of the forecasters and rankers, and the walk-forward choice |
| `train_run.json` | Params, data and code fingerprints, git commit, package versions |

`evaluate.py --split <split>` writes `metrics_<split>.json` and a `<split>/` folder:

| File | Contents |
|---|---|
| `forecasters.csv`, `risk_forecasters.csv` | Scores of the return and risk forecasters |
| `diagnostics.csv` | Each forecaster on train, train-dev, dev and the evaluated split: bias, variance, data mismatch |
| `per_goal.csv` | Every strategy and investor: CE, return, volatility, drawdown, turnover, violations |
| `ce_by_goal.csv` | CE per strategy and investor |
| `deltas.csv` | CE minus the main baseline, with 95% block-bootstrap intervals |
| `vs_ours.csv` | Our ranker minus every other strategy, same intervals |
| `weekly.csv` | Weekly return, score and turnover of every strategy and investor |
| `run.json` | Manifest of the evaluation |

## Output files (stage 2)

A panel experiment (`"pipeline": "panel"`) is rolling-origin: each evaluation year has its own models, trained on
the years before it, so `train.py` and `evaluate.py` both take `--split val|test`.

| File | Written by | Contents |
|---|---|---|
| `checkpoints/<year>/` | `train.py` | Learned variants and DeepPPP networks for that evaluation year, and `index.json` (chosen candidate, epochs, files). The simple policy has none. |
| `train_<split>.log`, `evaluate_<split>.log` | both | Everything printed |
| `<split>/ranker_choices.csv`, `<split>/ranker_selection.csv` | `train.py` | Walk-forward choice per year and variant, and every candidate's scores |
| `<split>/train_run.json`, `<split>/run.json` | both | Manifests: params, runtime flags, data fingerprint, code fingerprint, git commit, package versions |
| `<split>/summary.md` | `evaluate.py` | Start here: CE per investor, ours minus each strategy, consistency, skill gate |
| `<split>/ce_by_goal.csv`, `ce_by_year.csv`, `per_goal.csv`, `deltas.csv`, `vs_ours.csv`, `consistency.csv`, `skill_gate.csv`, `weekly.csv.gz` | `evaluate.py` | See `panel/reporting.py` |
| `metrics_<split>.json` | `evaluate.py` | Headline numbers for `synthesize_results.py`: average CE per strategy, ours minus each (with interval), consistency violations |

A forecaster experiment (`"pipeline": "panel_forecast"`) writes its forecast file under the data root, and in its
folder `forecast_training.csv`, `forecast_scores.csv`, `checkpoints/<year>/`, `train.log` and `run.json`.

Weights, logs and `weekly.csv.gz` are not committed; tables and manifests are.

## Rules against look-ahead

- Features at a decision use data up to that day's close only.
- A portfolio is held until the next decision: 4 trading days in holiday weeks, not a fixed 5.
- Weeks whose label window crosses a split boundary are dropped.
- Normalization uses training data only. Ranks within a week use that week's stocks only.
- News dated day D counts from the next trading day. Earnings released after 16:00 New York time count from the
  next day. Earnings surprise counts from the day after the filing.
- Early stopping and model selection use dev years. Walk-forward folds are rebuilt from earlier years only.
- Stage 2 retrains every January on earlier years, so every forecast is out of sample.
- A random 10% of stage 1's training weeks is held out as the train-dev set, for diagnostics only.

Stage 1 splits: train 2010-2017 (history from 2005), dev 2018, validation 2019-01 to 2020-06, test 2021-2023.
Stage 2: development 2015-01 to 2020-06 (`--split val`, `panel/config.py: VAL_YEARS`), test 2021-01 to 2023-11
(`--split test`, `TEST_YEARS`).

## Metrics

- **Score.** Per week, `U = sum of daily returns - gamma/2 * sum of squared daily returns - kappa * losses -
  cost * turnover`. `CE = 52 * mean(U)`, in % per year, per investor.
- **Violations.** The share of weeks in which a more cautious investor holds more of a stock, or more predicted
  risk, than a less cautious one; and the share of weeks beyond the investor's loss limit.

## How the ranker keeps its guarantees

Code: `model/certified.py`, `model/controller.py`, `training/certified.py`; on the panel, `panel/policy.py`.
The simple policy (`panel/simple.py`) is the same structure with every learned head at its neutral value: the
shared mix is the cost-aware Markowitz portfolio itself, the share invested is the Merton share `rho / gamma`
(lowered for loss aversion), and there is no risk-miss input. The guarantees below hold for it unchanged.

| Step | What it does |
|---|---|
| Shared stock mix | One mix per family of investors: the cost-aware Markowitz portfolio, shifted by a linear score on the stock features, with at most 10% in one stock |
| Share invested | A network output that can only fall as risk aversion or loss aversion rises |
| Risk-miss signal | How much the optimizer underestimated risk over the past 13 weeks; an input to the share invested |
| No-trade bands | Trades happen only beyond a band whose width all investors share, which keeps their order |
| Loss-limit controller | Caps each investor's share invested after losses; caps are taken in order of caution |

**C1, consistency.** Every investor holds `x_i * p`. The share `x_i` is non-increasing in caution, clipping to a
band of common width keeps the order, price moves keep it, and the caps are taken in order. Starting from all
cash, the order holds every week.

**C2, loss limits.** The cap follows `theta <- min(0, theta + eta * (alpha - breach))`. Summing the updates gives
a breach rate of at most `alpha + (log(1/L) + eta) / (eta T)`, for loss limit `L`, allowed breach rate `alpha`
and `T` weeks, whatever the returns.

**C3, skill gate** (`panel/skill.py`). A running bet on the return forecast's weekly rank IC. The forecast is
used only while the bet's winnings reach 10. A forecast with no skill is ever used with probability at most 10%.

Training maximizes each investor's score over simulated 13-week stretches of the policy's own holdings. The
number of epochs is chosen walk-forward on earlier years, and may be zero.

## Baselines

| Baseline | Notes |
|---|---|
| Cash; SPY + cash | Sanity checks. SPY + cash invests `min(1, ratio / gamma)`, with the ratio from earlier years. |
| Markowitz with Ledoit-Wolf, HAR or deep risk | Cost-aware, at most 10% in one stock; equal expected returns unless a return forecast is added. With the deep risk forecast it is the strongest baseline. |
| Markowitz + deep returns | Expected return = market mean + IC x volatility x the forecast's z-score. The IC is last year's, or with the skill gate the long-run IC while the gate is open. On the panel only with `data.use_return_forecast`. |
| DeepPPP (Simon, Weibels and Zimmermann 2025) | Deep Parametric Portfolio Policies: equal weights plus a network's tilt on stock characteristics, trained on the investor's utility, one network per investor. Fully invested as published. Code: `model/published.py`, `training/published.py`; on the panel, `panel/policy.py`. |
| DeepPPP + cash | Our extension: the stock mix times a learned invested share that reads the market features. |
| DLPO (Zhang, Zohren and Roberts 2020) | LSTM over 50 days of all stocks' returns to softmax weights, trained on the Sharpe ratio; one portfolio for all investors. Stage 1 only, since it needs a fixed stock list. |

DeepPPP and DLPO are our reimplementations from the papers, run in the same backtest with the same costs, cap
and early stopping as our ranker. They are not the authors' code.

## Adding a strategy

Stage 1: implement `strategies.base.Strategy` (`name`, `goal_aware`, `weights(...)`), add it to
`build_strategies` in `strategies/registry.py`, and add a test in `tests/test_strategies.py`.

Stage 2: a policy for every investor at once is a `Variant` in `panel/experiment.py` (`simple_variants` /
`learned_variants`). A model with the `CertifiedPolicy` interface (`mix`, `exposure`, `bands`; see
`panel/simple.py`) runs through `policy.decide` and keeps C1 and C2. A baseline that decides each investor
separately is a `policy(week, holdings, goal) -> weights` function for `panel/backtest.backtest`.
