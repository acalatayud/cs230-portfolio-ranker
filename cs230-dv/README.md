# One portfolio policy for many investors

Each week this code recommends a stock portfolio for several investors with different goals: how much risk they
accept, how much they dislike losses, and a weekly loss limit. One small network serves all of them, and it
guarantees that a more cautious investor never holds more of any stock than a less cautious one.

Start with [`final_report.md`](final_report.md) for what we did and found. This README covers the model, what
it is compared with, and how to run the code.

## What is here

| Stage | Data | Where | Status |
|---|---|---|---|
| 1 | 37 large US stocks, prices only | top-level scripts, `experiments/base_model/` | done |
| 2 ("v2") | 500 and 1000 most traded US stocks, with FinBERT news and SEC earnings | `src/portfolio_ranker/panel/` | done: development runs and the 2021-2023 test, 3 seeds |

## The model

| Part | Architecture | Parameters |
|---|---|---|
| FinBERT | `ProsusAI/finbert`, pretrained and frozen. Scores each headline as positive minus negative. | about 110 million, not trained by us |
| Risk forecaster | 2-layer GRU (64 units) over 60 days of returns, range, volume and news; a 32-unit layer on 17 weekly features; linear output. Predicts next week's volatility. Loss: QLIKE. | about 40,000 |
| Return forecaster | The same network with two outputs: the stock's return over 1 week and over 4 weeks, with market and industry moves removed and scaled by volatility. Loss: minus the correlation (Pearson) between forecast and target within each week. | about 40,000 |
| Skill gate | No network. A running test on the return forecast's weekly rank correlation; the forecast is used only while the test shows it has skill. | 0 |
| Policy, structure | A cost-aware Markowitz mix built with the risk forecast, shared by all investors. A fixed rule sets each investor's share invested, falling with caution. No-trade bands. A controller caps exposure after losses. | 0 |
| Policy, trained ("certified ranker") | The same structure with learned adjustments: a linear score over 18 stock features shifts the mix, and two small networks (8 -> 32 -> outputs, ReLU) adjust the share invested and the band. | 760 |

Both forecasters are retrained every January on earlier years only, so every forecast is out of sample. The
policy is reported both ways: the structure alone scored best on the development years, the trained version
on the test years.

**Three guarantees, by construction:**
- **C1.** A more cautious investor never holds more of any stock than a less cautious one.
- **C2.** Each investor's loss limit is breached in at most a bounded share of weeks.
- **C3.** A return forecast with no skill is ever used with probability at most 10%.

## What it is compared with

| Method | What it is | Notes |
|---|---|---|
| Cash; SPY + cash | Sanity checks | |
| Markowitz, Ledoit-Wolf risk | Classical optimizer, one run per investor | The starting baseline |
| Markowitz + HAR risk | With a classical volatility forecast | |
| Markowitz + deep risk | With our GRU risk forecast | The strongest baseline, and the one we compare against |
| Markowitz + deep risk + deep returns | Also with our return forecast, with and without the skill gate | |
| DeepPPP | Deep Parametric Portfolio Policies (Simon, Weibels and Zimmermann, Management Science 2026; working paper 2023): a network tilts an equal-weight portfolio by stock characteristics, trained on the investor's utility, one network per investor | Our reimplementation, not the authors' code. As published it is always fully invested. |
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
| GRU, LSTM, Transformer and 1D CNN encoders for the forecasters (main pipeline, 3 seeds each) | Risk: GRU ranks volatility best with the fewest parameters; the Transformer overfits. Returns: no reliable difference | GRU |
| GRU risk forecaster | Beats HAR in 12 of 12 years, including the three test years | Yes |
| GRU return forecaster on raw returns | Rank correlation +0.012; hurts Markowitz after costs | Replaced |
| GRU return forecaster on industry-neutral returns, 1 and 4 weeks | Rank correlation +0.020; still does not pay after costs | Reported |
| Skill gate on the return forecast | Mixed: it cut Markowitz's loss from the forecast in two runs and added to it in one; no effect on our policy | As a safeguard |
| Training the policy against leaving it untrained | Development: untrained is higher (+1.9 against +1.3, and +2.9 against +1.8). Test: trained is higher (-4.5 against -6.1, and -4.4 against -8.4) | Both reported; untrained was pre-registered as primary |
| FinBERT news and earnings as inputs | Improve the risk forecast in 11 of 12 years. As policy inputs: no effect in development; on the test, earnings +0.9, news none. Removed from the forecasts too (post-hoc, 500 stocks): no difference in development, 1 to 3 %/yr worse on the test, not tested for significance | Reported both ways |
| 25 bp trading cost beyond the 500 most traded stocks | The lead on 1000 stocks is unchanged | Reported |

Not tested: other forecaster sizes in stage 2, fine-tuning FinBERT, the text of earnings calls, monthly
rebalancing.

## Results

CE is the risk-adjusted return per investor in % per year, averaged over seven investors. 3 seeds.
Development is 2015-01 to 2020-06. The test is 2021-01 to 2023-12, run once after the comparison was fixed in
`experiments/PREREGISTERED.md`.

| Strategy | Development, 500 | Development, 1000 | Test, 500 | Test, 1000 | Consistency violations, per stock |
|---|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +2.2 | +2.2 | |
| Ours, structure only | +1.9 | +2.9 | -6.1 | -8.4 | 0% |
| Ours, trained | +1.3 | +1.8 | -4.5 | -4.4 | 0% |
| Markowitz + deep risk | +0.7 | +0.3 | -7.2 | -7.7 | 91-94% |
| DeepPPP + cash | -6.5 | -4.5 | -2.3 | -1.1 | 95-98% |
| DeepPPP as published | -14.0 | -14.8 | -15.4 | -12.3 | 98-100% |

- **The guarantee holds on the test years:** 0% consistency violations. The others break it stock by stock in
  85-100% of cases, and in portfolio risk in 0-13% (both measures are in `final_report.md`, sections 8.4 and 9.4).
- **News and earnings** improve the risk forecast. Their effect on the portfolios is not established.
- **Pre-registered comparison** (structure only minus Markowitz + deep risk, test, 500 stocks): +1.1, with a
  95% interval of -0.8 to +3.1. Positive and not significant, as predicted. On 1000 stocks: -0.7 (-3.9 to +3.2).
- **The trained policy** is above every Markowitz version in all four runs. On the test its lead over
  Markowitz + deep risk is +2.8 (+0.4 to +5.4) on 500 stocks. This was a secondary comparison.
- **No stock strategy beat cash on the test years**, and DeepPPP with a cash share scored above ours, within
  noise.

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

Run everything from the main repo root, with its environment (`.venv`, which has torch, transformers, cvxpy and
pyarrow). It needs the main repo's price panel in `data/processed/panel/`. On a Mac the forecasters use the
Apple GPU (`--device mps`); with an NVIDIA GPU use `--device cuda`.

**1. Downloads** (about 23 GB; the SEC asks for a contact in the User-Agent):

```bash
curl -fL -C - -o data/raw/fnspid/nasdaq_exteral_data.csv \
  https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv
curl -fL -A "research <your-email>" -o data/raw/edgar/companyfacts.zip \
  https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip
```

**2. News and earnings features** (about 1.5 hours, resumable):

```bash
export PYTHONPATH=cs230-dv/src PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m portfolio_ranker.panel.news_build --root .    # FinBERT scores -> data/processed/panel/news.npz
.venv/bin/python -m portfolio_ranker.panel.earnings --root .      # earnings dates, surprises, industry codes
```

**3. Forecasters and evaluation, 2015 to mid-2020** (about 14 hours as one chain):

```bash
sh cs230-dv/scripts/run_final_dev.sh
```

It trains the forecasters with 3 seeds, then evaluates every strategy on 500 and 1000 stocks. Each result folder
gets a `summary.md` (start there), `ce_by_goal.csv`, `ce_by_year.csv`, `deltas.csv` (each strategy minus
Markowitz + deep risk, with intervals), `vs_ours.csv` (the trained ranker minus each strategy), `consistency.csv`,
`per_goal.csv`, `skill_gate.csv` and `run.json`.

For a quick look, run one step with 1 seed (about an hour each):

```bash
.venv/bin/python -m portfolio_ranker.panel.forecast --panel data/processed/panel/panel_1000.npz \
  --news data/processed/panel/news.npz --earnings data/processed/earnings --out data/processed/forecasts \
  --device mps --seeds 1 --last-year 2020 --tag preview
.venv/bin/python -m portfolio_ranker.panel.run cs230-dv/experiments/my_preview \
  --panel data/processed/panel/panel_1000.npz --news data/processed/panel/news.npz \
  --earnings data/processed/earnings --forecasts data/processed/forecasts/preview.npz \
  --har data/processed/forecasts/har.npz --seeds 1 --published-seeds 1 --device cpu --workers 6
```

**4. The test years.** These were run once, after `experiments/PREREGISTERED.md` was committed.
The script refuses to overwrite the saved results:

```bash
sh cs230-dv/scripts/run_test.sh
```

`python -m portfolio_ranker.panel.run /tmp/syn --synthetic --seeds 1` checks the code on fake data, with no
downloads.

## Test

```bash
pytest -m "not slow"    # a few minutes
pytest                  # everything, including end-to-end runs
```

The tests that matter most change every price, headline and earnings event after a cutoff date and check that
nothing the model sees on or before that date changes.

## Layout

```
cs230-dv/
├── build_dataset.py, train.py, evaluate.py,       entry points for stage 1
│   search_hyperparams.py, synthesize_results.py
├── experiments/        one folder per experiment: params.json or run.json, and result tables
├── src/portfolio_ranker/
│   ├── data/           data sources, features, splits
│   ├── model/          networks, the loss (investor score), the loss-limit controller
│   ├── training/       training loops, walk-forward selection, early stopping
│   ├── strategies/     every portfolio rule behind one interface
│   ├── evaluation/     backtest, metrics, bootstrap
│   ├── panel/          stage 2: news, earnings, forecasters, skill gate, baselines, evaluation
│   ├── params.py       hyperparameters (what params.json may contain)
│   └── utils.py        seeding, logging, checkpoints
├── scripts/            run_final_dev.sh, run_test.sh and one-off analyses
└── tests/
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

- The test years (2021-2023) were run once, after `experiments/PREREGISTERED.md` was committed. Neither changes.
- Numbers from synthetic runs are never reported.
- Every reported number names the result folder it came from.
