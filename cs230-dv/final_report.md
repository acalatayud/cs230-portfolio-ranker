# Goal-consistent portfolios for many investors, with deep forecasts from news and earnings

Working report. Status: 2026-12-01.

> **Read this first.** The v2 numbers below come from 1-seed development previews (2015-01 to 2020-06). The final
> 3-seed runs, the price-only comparison and the 2021-2023 test years are still to come; each place that will
> change is marked **[pending]**. Details and sources for every number are in `EXPERIMENTS.md`.

## 1. Summary

- **Question.** Can one model recommend a weekly stock portfolio for investors with different goals (risk aversion,
  loss aversion, loss limits), using news sentiment (FinBERT) and earnings reports, and do better than the
  milestone's Markowitz baseline and published deep-learning portfolios?
- **What we built.** A small policy network with three guarantees that hold by construction, fed by two deep
  forecasters (GRUs on prices, FinBERT news and earnings).
- **What we found.**
  - The policy is the only method with no consistency violations (0% against 80-98%).
  - It has the highest average score of all strategies, but its lead over the strongest fair baseline is not
    statistically significant (+1.6 %/yr [-2.3, +6.8] on 1000 stocks).
  - It is clearly better for cautious investors and slightly worse for aggressive ones.
  - The deep risk forecaster beats the classical HAR model in 9 of 9 years.
  - The deep return forecaster has real but small skill, and does not pay after trading costs.
  - FinBERT news and earnings make the risk forecast more accurate, but the portfolios are no better with them
    than with prices alone.
  - The large gains reported at the milestone stage did not survive a corrected protocol and fair baselines.

## 2. Datasets

| Dataset | Source | What we use | Size |
|---|---|---|---|
| 37-stock universe (stage 1 testbed) | Yahoo Finance | Daily prices and volume for 37 large US stocks in 10 sectors, plus SPY | 2004-2023 |
| Market indicators (stage 1) | FRED | VIX, 10-year Treasury yield | Daily |
| Daily prices and volume | FNSPID (`full_history.zip`) | Returns, high/low range, dollar volume | US stocks, 2008-01 to 2023-12 |
| News headlines | FNSPID (`nasdaq_exteral_data.csv`, 22 GB) | Headline text and date per ticker | 2.44M headlines matched to our stocks; 1.49M unique titles |
| Earnings dates | SEC EDGAR `submissions.zip` | 8-K filings with item 2.02, with acceptance time | Median 4 per company-year; 91-98% of the top 500 covered each year |
| Earnings per share | SEC EDGAR `companyfacts.zip` (XBRL) | Diluted EPS as first reported, for earnings surprise | 76-92% of the universe; sparse before 2013 |
| Industry codes | SEC EDGAR `submissions.zip` | 2-digit SIC code per company | 100% of the universe, 68 industries |
| Cash rate | FRED `DFF` | Federal funds rate | Daily |
| Market | SPY | Market return and volatility | Daily |

**Universe.** Each week, the 500 or 1000 most traded common stocks by 60-day dollar volume, chosen with data
available that week. About 1,800 different stocks enter the 1000-stock universe over time. Stage 1 also used a
100-stock subset and the 37 hand-picked large stocks.

**The project had two stages**, with different protocols:

| | Stage 1 (2026-11-10 to 11-29) | Stage 2, "v2" (from 2026-11-30) |
|---|---|---|
| Inputs | Prices only: 11 ranked stock signals, 4 market indicators | Prices + FinBERT news + earnings |
| Training | 2010-2017 (history from 2005), dev year 2018 | Retrained every January on all earlier years |
| Evaluation | Validation 2019-01 to 2020-06, 76-77 weeks | Development 2015-01 to 2020-06, 286 weeks |
| Investors | 8, including one with stock exclusions (ESG) | 7 (the panel has no sector tags for exclusions) |
| Test years 2021-2023 | Not used | Not used yet; to be run once after the design is frozen |

**Timing rules, so no input sees the future.** News dated day D counts from the next trading day. Earnings
released after 16:00 New York time count from the next day. Earnings surprise counts from the day after the
filing. Holding periods end at the next decision, so holiday weeks have 4 days.

**Known limits of the data.** The stock list comes from companies that exist today (survivorship bias). EDGAR's
industry codes are current, not historical. News coverage is thinner before 2013 and for smaller stocks.

## 3. How results are measured

- **Investors.** Seven: risk aversion gamma = 3, 9, 18, 35; gamma = 5 and 26, which the model never trains on; and
  a loss-averse investor (gamma = 9, extra penalty on losses).
- **Score.** Each week `U = return - gamma/2 * return^2 - kappa * loss - cost * turnover`, with 10 bp trading cost
  and at most 10% in one stock. **CE = 52 x average U**, in % per year: the guaranteed return the investor would
  accept instead of the strategy. Cash scored +1.1 %/yr over the development period.
- **Comparison.** Ours minus each strategy on the same weeks, with a 95% interval from a paired 4-week block
  bootstrap, and Holm correction across the seven investors.
- **Other measures.** Consistency violations, loss-limit breaches, turnover, drawdown, CE by year.

## 4. Approach

### 4.1 The final system

```
 Headlines        SEC filings        Daily prices, volume
     |                 |                     |
  FinBERT        earnings events             |
  (frozen)       dates, surprise             |
     +-----------------+---------------------+
                       |
          Two GRU forecasters (about 40k parameters each)
            risk:   next week's volatility per stock
            return: stock ranking over 1 and 4 weeks
                       |
          Skill gate: the return forecast passes only
          while a running test shows it has skill
                       |
          Certified ranker (760 parameters)
            one shared stock mix x a cash share per investor
            + loss-limit controller
                       |
          A portfolio for each investor
```

| Stage | Details |
|---|---|
| FinBERT | `ProsusAI/finbert`, pretrained, not fine-tuned. Score = P(positive) - P(negative) per headline. Features: 5-day sentiment, sentiment change, unusual news volume, has-news; market-wide sentiment and volume. |
| Earnings | Latest announcement return (3 days around the 8-K, minus SPY), days since it, standardized earnings surprise (SUE), announcement expected next week. |
| Risk forecaster | 2-layer GRU (64 units) over 60 days + 32-unit MLP on 17 weekly features. Loss: QLIKE on realized variance. Refit every year; 3 seeds averaged. |
| Return forecaster | Same network, two heads. Target: return minus market and industry moves, scaled by volatility, over 1 week and 4 weeks. Loss: minus the weekly rank correlation. |
| Skill gate | A sequential test on the forecast's weekly rank IC (section 6.3). |
| Certified ranker | Starts from a cost-aware Markowitz mix built with the deep risk forecast; a linear tilt over 18 stock features; an exposure head (8 -> 32 -> 3) and a no-trade-band head (8 -> 32 -> 2). Trained on 13-week simulations of each investor's own utility; the number of epochs is chosen walk-forward. |

**Why this shape.** The forecasters learn from about 1000 stocks x 450 weeks, so capacity goes there. The policy
learns from a few hundred weeks, so it is tiny, and its fixed structure is what makes the guarantees hold.

### 4.2 Baselines

| Baseline | What it is |
|---|---|
| All cash; SPY + cash | Sanity checks |
| Markowitz, Ledoit-Wolf | The milestone baseline |
| Markowitz + HAR risk | Classical risk forecast |
| **Markowitz + deep risk** | **The strongest baseline: it uses our own risk forecaster** |
| Markowitz + deep risk + deep returns | Also uses our return forecaster (ungated, and gated) |
| DeepPPP (Simon, Weibels and Zimmermann 2025) | Deep Parametric Portfolio Policies: a network tilts an equal-weight portfolio by stock characteristics, trained on the investor's utility, one network per investor. Our reimplementation, not the authors' code. As published it is always fully invested. |
| DeepPPP + cash | Our extension: the same with a learned cash share, so the comparison is not decided by cash alone |
| DLPO (Zhang, Zohren and Roberts 2020) | LSTM portfolio trained on the Sharpe ratio; our reimplementation; stage 1 only, since it needs a fixed stock list |

## 5. What we tried, in order

Steps 1-10 are stage 1; steps 11-17 are stage 2.

| # | What we tried | Universe | Result | Kept? |
|---|---|---|---|---|
| 1 | Return forecasters: Ridge, gradient-boosted trees, LSTM (3 seeds), ensemble | 37 stocks | Validation rank IC about 0: they fit noise | No |
| 2 | HAR risk model | 37 stocks | Volatility rank IC 0.48 against 0.43 for trailing volatility | Yes, as the reference |
| 3 | Milestone ranker (`ranker_v0`), rerun | 500 stocks | CE -8.5 / -40.2 / -65.6 / -84.3; turnover 58-82% a week. Its 10% cap was only a training penalty: over 10% in one stock in 74% of weeks for gamma = 3 | No (cap bug fixed in the main repo) |
| 4 | Ranker v1: FiLM goal conditioning, attention across stocks, consistency by penalty, learned trade gate | 37 stocks | Significantly worse than the baseline for 4 of 8 investors; 2.3% violations; the trade gate collapsed to all cash | No |
| 5 | **Certified ranker**: consistency and loss limits by construction | 37 stocks | 0% violations (baseline 17.5%); removing the loss-limit controller cost 5-8 %/yr; turnover too high at 16% | **Yes** |
| 6 | More history (from 2005), risk-miss input, linear or attention mix | 37 stocks | Dev loss improved (0.083 -> 0.055), validation did not; the untrained structure was best | Linear mix kept |
| 7 | Walk-forward selection instead of one dev year | 37 stocks | Better for 6 of 8 investors; it chooses 1 epoch | Yes |
| 8 | Turnover diagnosis, then a cost-aware stock mix | 37 stocks | About 90% of turnover came from the shared mix changing. With the cost-aware mix: turnover 16% -> 4%, CE +2.7 [+0.1, +6.1] over the cost-free version | Yes |
| 9 | Published methods reimplemented: DeepPPP (Simon et al. 2025), LSTM portfolio DLPO (Zhang et al. 2020) | 37 stocks | Ours ahead in all 16 comparisons under the stage 1 protocol, where both were fully invested (see section 7) | Baselines kept, corrected in stage 2 |
| 10 | 100, 500 and 1000 stocks | panel | Ours highest at every size under the stage 1 protocol (section 7) | 500 and 1000 kept |
| 11 | **Review and corrected protocol** (section 7) | all | The stage 1 headline gains were inflated | Yes |
| 12 | FinBERT news and SEC earnings as inputs | panel | They improve the risk forecast in 8 of 9 years (volatility IC 0.614 against 0.600 on prices only) and do not improve the return forecast. They do not improve the portfolios: ours scores +1.6 with them and +2.2 without, within noise | Kept as the planned configuration; prices only reported beside it |
| 13 | Deep risk forecaster (GRU) | 1000 stocks | Beats HAR in 9 of 9 years | **Yes** |
| 14 | Deep return forecaster v1 (raw return target) | 1000 stocks | Rank IC +0.012; made Markowitz 5.8 %/yr worse | Replaced |
| 15 | Deep return forecaster v2 (industry-neutral, 2 horizons) | 1000 stocks | Rank IC +0.019; made Markowitz 2.7 %/yr worse | Yes |
| 16 | **Skill gate** on the return forecast | 500 and 1000 stocks | Mixed: for Markowitz it cut the loss from the forecast in two runs (1000 stocks: -2.7 to -0.7) and added to it in one (500 stocks: +0.0 to -1.1). No change to our policy's score. | Yes, as a safeguard with a guarantee, not as a gain |
| 17 | Fair published baseline: DeepPPP with cash | panel | DeepPPP improves from -15.0 to -4.4 %/yr | Yes |

**Also done in stage 1:** ablations (no controller, no bands, cost-free mix, untrained, early-stopped on 2018),
3-seed averaging, and train / train-dev / dev diagnostics. The code was restructured around `build_dataset.py`,
`train.py` and `evaluate.py`, with one `params.json` per experiment and a golden test that checks the tables
reproduce exactly.

**Discussed but not done:** deep RL (PPO), a CNN on chart images, a pretrained sequence encoder, a capacity sweep
of the forecasters, other dropout values, fine-tuning FinBERT, monthly rebalancing, prices for 2024-2026. A size
ablation of the risk forecaster is the cheapest addition.

## 6. What is new

### 6.1 Consistency by construction (C1)

Every investor with the same allowed stocks holds the same mix; only the share invested differs, and it can only
fall as the investor gets more cautious. So a more cautious investor never holds more of any stock. Methods that
optimize each investor separately break this in 80-98% of weeks.

*Why it holds.* Each portfolio is `x_i * p`: a shared mix `p` times an exposure `x_i`. The exposure network is
monotone in risk aversion and loss aversion, and the loss-limit caps are applied in order of caution. So
`x_i <= x_j` whenever investor `i` is more cautious than `j`, and then `x_i * p <= x_j * p` stock by stock.

### 6.2 Loss limits for every investor at once (C2)

An adaptive-conformal controller caps each investor's exposure after losses, applied in order of caution so C1
still holds. The share of weeks beyond the investor's loss limit `L` is at most
`alpha + (log(1/L) + eta) / (eta T)` for any sequence of returns, where `alpha` is the allowed breach rate and
`eta` the controller's step size.

*Why it holds.* The cap follows `theta <- min(0, theta + eta * (alpha - breach))`. Summing the updates over `T`
weeks bounds the number of breaches, and `theta` cannot fall far below `log L`, because an exposure of at most `L`
cannot lose more than `L`.

### 6.3 Skill gate (C3), added after the previews

- Each finished week gives the forecast's rank IC, a number in [-1, 1].
- A running bet `M = prod (1 + lambda * IC)` tracks the evidence, with stakes set from earlier weeks only.
- The forecast is used only while `M >= 10`, scaled by its long-run IC shrunk toward zero.
- **Guarantee:** a forecast with no skill is ever used with probability at most 10% (Ville's inequality), with
  no assumption about return distributions.

Monitoring signals with CUSUM charts and testing risk forecasts with e-processes both exist in the literature. We
found no method that uses an anytime-valid test to admit a learned return forecast into a goal-consistent
portfolio policy; the claim is "to our knowledge", based on a short search.

### 6.4 One model for investors it never saw

The policy trains on four investors and is evaluated on two others (gamma = 5, 26). DeepPPP needs one network per
investor and is trained directly on those two.

## 7. Stage 1 results, and what the review found in them

**What stage 1 reported** (validation 2019-01 to 2020-06, 76-77 weeks; CE in % per year):

| 500 stocks | gamma = 3 | gamma = 9 | gamma = 18 | gamma = 35 | Average |
|---|---|---|---|---|---|
| Markowitz, equal returns (baseline) | 6.3 | -12.6 | -22.4 | -15.2 | -10.9 |
| DeepPPP, fully invested | 5.0 | -12.8 | -34.0 | -76.6 | -29.6 |
| Milestone ranker (`ranker_v0`) | -8.5 | -40.2 | -65.6 | -84.3 | -49.6 |
| Certified ranker (ours) | 15.1 | 4.8 | 1.1 | 0.3 | +5.3 |
| Ours - Markowitz | +8.8 [-17, 49] | +17.4 [-10, 67] | +23.5 [-6, 78] | +15.4 [-3, 49] | +16.3 [-7, 60] |

| Universe | Markowitz | DeepPPP | Ours | Ours - Markowitz |
|---|---|---|---|---|
| 100 stocks | -6.9 | -26.5 | +0.9 | +7.9 |
| 500 stocks | -10.9 | -29.6 | +5.3 | +16.3 |
| 1000 stocks | -15.0 | -36.4 | +9.0 | +24.1 |

On 37 stocks, against the stronger Markowitz + HAR baseline, ours was within noise: -2.1 against -0.6 on average
(difference -1.5 [-5, 3]), with 0% consistency violations against 15.3%, and turnover of 4% a week.

Stage 1 concluded that ours gave every investor the highest score and that its lead grew with universe size.
None of the gaps against Markowitz was statistically significant, and the review below shows why the size of
the lead should not be trusted.

**What the review found:**

| Problem | Effect |
|---|---|
| Holiday weeks counted one day twice (17% of weeks) | Returns and risk slightly wrong; one day leaked into holdings |
| Walk-forward used statistics from later years | Model selection saw the future |
| Published baselines forced to hold 100% stocks | Most of the reported "+79 %/yr over DeepPPP" for the cautious investor |
| The 500/1000-stock baseline was Markowitz without a risk forecast | Easy to beat |
| News and earnings never reached the ranker | The original idea was untested |
| 77 validation weeks, mostly the COVID period, looked at many times | Wide intervals and selection risk |

**Before and after:**

| Ours minus the Markowitz baseline, average CE | Stage 1 | Stage 2 |
|---|---|---|
| 500 stocks | +16.3 [-7, 60] | +0.5 [-2.1, +3.6] |
| 1000 stocks | +24.1 [-9, 86] | +1.6 [-2.3, +6.8] |

The two columns differ in baseline (no risk forecast against our deep risk forecast), period (77 against 286
weeks), investors (4 against 7) and the bug fixes, so the drop cannot be assigned to one cause. What stage 1 got
right, and stage 2 confirms, is the design: guarantees by structure, the cost-aware mix, walk-forward selection,
and the finding that the risk forecast is useful while return forecasts are not.

## 8. Results (1-seed previews, 2015-01 to 2020-06) **[pending: final 3-seed runs]**

### 8.1 Forecasters (1000 stocks, 2012-2020)

| | Deep (ours) | HAR | Trailing volatility |
|---|---|---|---|
| Volatility rank IC, range over years | **0.57-0.65** | 0.52-0.60 | 0.47-0.57 |
| Lowest QLIKE | **9 of 9 years** | 0 | 0 |

| Return forecaster | Average rank IC | Negative years | IC on the industry-neutral return |
|---|---|---|---|
| v1 | +0.012 | 2016, 2017 | not measured |
| v2 | +0.019 | 2016, 2019 | +0.034, positive in 9 of 9 years |

**Do FinBERT news and earnings help the forecasts?** The same forecaster trained on prices only (9 weekly
features, no news in the 60-day sequence), 1 seed, averages over 2012-2020:

| Forecast | HAR | GRU, prices only | GRU, prices + news + earnings |
|---|---|---|---|
| Volatility rank IC | 0.566 | 0.600 | **0.614** |
| QLIKE (lower is better), gain over HAR | 0 | 0.054 | **0.104** |
| Return rank IC | n/a | +0.017 | +0.019 |
| Return rank IC, industry-neutral | n/a | +0.035 | +0.034 |

- **Risk: yes.** News and earnings improve the volatility forecast in 8 of 9 years (all but 2020). About half of
  the deep model's gain over HAR comes from the GRU on prices and half from adding news and earnings.
- **Returns: no.** The return forecast is as good without them.

### 8.2 Strategies: average CE over the seven investors, % per year

| Strategy | 500 stocks | 1000 stocks |
|---|---|---|
| All cash | +1.1 | +1.1 |
| SPY + cash | +0.3 | +0.3 |
| Markowitz, Ledoit-Wolf (milestone) | -1.8 | -2.2 |
| Markowitz + HAR risk | -0.3 | -0.5 |
| Markowitz + deep risk | +0.7 | +0.0 |
| Markowitz + deep risk + deep returns | -1.8 | -2.7 |
| Markowitz + deep risk + gated deep returns | not run | -0.7 |
| **Certified ranker (ours)** | **+1.2** | **+1.6** |
| DeepPPP as published | -14.7 | -15.0 |
| DeepPPP + cash | -6.6 | -4.4 |

The 500-stock column is from the first preview (return forecaster v1, no gate); the 1000-stock column is from the
second (v2, with the gate). Ours scored +1.6 on 1000 stocks in both.

Ours minus Markowitz + deep risk: **+0.5 [-2.1, +3.6]** on 500 stocks, **+1.6 [-2.3, +6.8]** on 1000.

**The whole system without news and earnings** (1000 stocks; price-only forecaster, ranker and DeepPPP;
`experiments/v2_preview2_1000_price/`):

| Average CE, % per year | With news and earnings | Prices only |
|---|---|---|
| Markowitz + HAR risk (uses neither) | -0.5 | -0.5 |
| Markowitz + deep risk | +0.0 | +0.9 |
| Markowitz + deep risk + deep returns | -2.7 | -1.5 |
| Markowitz + deep risk + gated deep returns | -0.7 | -0.0 |
| **Certified ranker (ours)** | **+1.6** | **+2.2** |
| DeepPPP + cash | -4.4 | -4.2 |
| Ours minus Markowitz + deep risk | +1.6 [-2.3, +6.8] | +1.2 [-2.4, +6.2] |
| Consistency violations, ours | 0.0% | 0.0% |
| Skill gate open, share of weeks by year 2015-2020 | 49, 65, 90, 100, 96, 96% | 0, 25, 0, 8, 0, 0% |

- **News and earnings do not improve the portfolios.** Every strategy that reads the deep forecasts scores the
  same or slightly higher without them. The differences (0.2 to 1.2 %/yr) are within what one seed can produce,
  so the finding is "no measurable benefit", not "harmful".
- **The better risk forecast does not carry through.** News and earnings raise the volatility rank IC in 8 of 9
  years, but the one year they do not is 2020, the year with the largest swings in CE.
- **Our result does not depend on them.** Ours has the highest average CE and no consistency violations with
  and without news and earnings, and the same lead over Markowitz + deep risk.
- **The gate treats the two return forecasts differently.** With news and earnings the forecast passes the skill
  test from 2017; on prices alone it almost never does, although the average rank ICs are close (+0.019 and
  +0.017). The test is sensitive to how steady the weekly IC is, so this is weak evidence that news and earnings
  make the return signal steadier. Neither forecast pays after costs.

### 8.3 By investor (1000 stocks, CE in % per year)

| Investor | Ours | Markowitz + deep risk | DeepPPP + cash |
|---|---|---|---|
| gamma = 3 | +7.3 | **+9.3** | +3.4 |
| gamma = 5 (never trained on) | +5.7 | **+7.0** | -0.7 |
| gamma = 9 | **+2.2** | +1.5 | -4.5 |
| gamma = 18 | **+0.1** | -2.0 | -7.1 |
| gamma = 26 (never trained on) | **-0.5** | -4.6 | -7.3 |
| gamma = 35 | **-1.0** | -7.0 | -9.0 |
| gamma = 9, loss-averse | **-2.6** | -4.0 | -5.8 |

For gamma = 35, ours earns the same return as Markowitz + deep risk (2.0% against 1.9% a year) with half the
volatility (4.1% against 8.4%), a third of the loss-limit breaches (1.0% against 3.8%) and less than half the
maximum drawdown (5.8% against 13.4%). These four figures are from the first 1000-stock preview.

### 8.4 Consistency violations (1000 stocks)

| Strategy | Share of investor pairs x weeks where the more cautious investor held more of a stock |
|---|---|
| **Ours** | **0.0%** |
| Markowitz, all versions | 94% |
| DeepPPP as published | 93.9% |
| DeepPPP + cash | 83.4% |

### 8.5 Skill gate

Share of weeks open, by year 2015-2020, and what the gate did to Markowitz + deep risk + deep returns:

| Run | Gate open | Ungated | Gated | Without the return forecast |
|---|---|---|---|---|
| 1000 stocks, news and earnings | 49, 65, 90, 100, 96, 96% | -2.7 | **-0.7** | +0.0 |
| 1000 stocks, prices only | 0, 25, 0, 8, 0, 0% | -1.5 | **-0.0** | +0.9 |
| 500 stocks, news and earnings | 15, 40, 2, 25, 8, 0% | **+0.0** | -1.1 | +0.7 |

The gate helped in two runs and hurt in one. On 500 stocks it was mostly closed in 2015, when the forecast
worked, and open for 40% of 2016, when it failed: a test that waits for evidence reacts late. In all three runs
the baseline is best with no return forecast at all. For our own policy the gate changes nothing measurable.

### 8.6 Ablations of our policy (500 stocks, 1 seed, `experiments/v2_preview2_500_ablations/`)

| Variant | Average CE | Ours minus it |
|---|---|---|
| Untrained (structure only, no learning) | +1.8 | -0.6 [-1.7, +0.7] |
| Without news | +1.4 | -0.2 [-1.1, +0.9] |
| Without earnings | +1.3 | -0.1 [-1.2, +1.0] |
| **Ours (full)** | **+1.2** | |
| Without the skill gate | +1.2 | +0.0 [-0.0, +0.0] |
| HAR risk, no return forecast | +0.9 | +0.3 [-2.1, +2.7] |
| Prices only, Ledoit-Wolf risk (stage 1 inputs) | +0.7 | +0.6 [-2.2, +3.3] |
| Markowitz + deep risk (best baseline) | +0.7 | +0.5 [-2.1, +3.5] |
| Markowitz, Ledoit-Wolf | -1.8 | +3.0 [-3.2, +12.1] |

Every variant of our policy has 0% consistency violations.

- **No single input matters measurably.** All seven variants lie between +0.7 and +1.8, and every difference has
  an interval that includes zero.
- **Training the policy does not help.** The untrained structure scores highest. This matches stage 1.
- **The structure is what carries the result.** With the same simple inputs (prices, Ledoit-Wolf risk), our
  structure scores +0.7 where Markowitz scores -1.8.
- **The deep risk forecast helps Markowitz more than it helps us:** +2.5 for Markowitz (-1.8 to +0.7), about +0.5
  for ours (+0.7 to +1.2). Our exposure rule already corrects for misjudged risk.

## 9. What worked

- **Guarantees by construction.** Zero consistency violations on real data, at no measurable cost in score.
- **Deep learning for risk.** The GRU beats HAR every year, and lifts Markowitz from -2.2 (Ledoit-Wolf) to -0.5
  (HAR) to +0.0 (deep) on 1000 stocks.
- **Structure over capacity.** The shared mix, the exposure head, exact caps and the cost-aware starting mix
  account for the policy's result; walk-forward chooses 0-6 epochs of training.
- **Generalizing across goals.** Investors never seen in training score between their trained neighbours.
- **Serving cautious investors.** The lead grows with caution: -2.0 at gamma = 3 to +6.0 at gamma = 35.
- **The skill gate's guarantee.** It holds by construction. Its practical effect is mixed (see "What did not
  work").
- **A stricter evaluation.** 286 weeks with yearly retraining, fair baselines, and look-ahead tests.

## 10. What did not work

- **Predicting weekly returns well.** Every return model is near noise. The best has rank IC +0.019 and loses
  money in Markowitz after 10 bp costs, even behind the gate (-0.7 against +0.0 without it).
- **Beating the best baseline on average.** The lead is +0.5 to +1.6 %/yr with intervals that include zero.
- **Training the policy.** On 500 stocks the untrained structure scores +1.8 and the trained policy +1.2. The
  learning in the policy adds nothing measurable; the deep learning that works is the risk forecaster.
- **The skill gate as a way to improve results.** It helped Markowitz in two runs and hurt in one, because it
  opens only after the evidence is in. It never changed our own policy's score.
- **Aggressive investors.** Markowitz + deep risk is ahead for gamma = 3 and 5. The gap is the first half of
  2020: ours cut exposure in the COVID crash and re-entered slowly. We did not tune on that one event.
- **Beating cash clearly.** No strategy is significantly better than cash over the development period.
- **Bigger policy networks, consistency by penalty, a scalar trade gate, early stopping on one year.** All
  dropped (section 5).
- **The milestone-stage headline.** It rested on a weak baseline, handicapped published baselines and three bugs.
- **News and earnings, the original idea.** They improve the risk forecast's accuracy, but not the return
  forecast (rank IC +0.019 with them, +0.017 without) and not the portfolios (ours +1.6 with them, +2.2 without;
  Markowitz + deep risk +0.0 and +0.9). On this data, FinBERT sentiment and earnings surprises add no measurable
  value for investors beyond what prices already carry.

### 10.1 Threats to validity

| Threat | Applies to | What we did about it |
|---|---|---|
| The wins over Markowitz are not statistically significant | Both stages | Reported with intervals; the claim is "matches", not "beats" |
| Wins for several investors and universe sizes are not independent: they share one market path | Both stages | Averages and per-year results reported; Holm correction across investors in stage 2 |
| Stage 1 compared against a Markowitz with no risk forecast on 500 and 1000 stocks | Stage 1 | Stage 2 gives Markowitz our own deep risk forecast |
| The published baselines could not hold cash | Stage 1 | Stage 2 adds DeepPPP + cash |
| Training the policy adds little: on 37 stocks the untrained structure scored -1.0 against -2.1 trained | Both stages | Stated; walk-forward may choose 0 epochs; the final runs include the untrained ablation |
| The period includes the March 2020 crash, which favours strategies that hold less stock | Both stages | 286 weeks instead of 77; results by year; still one crash in the sample |
| Validation weeks were used to make design decisions | Stage 1, and stage 2's development years | The 2021-2023 test years are untouched and will be run once after pre-registration |
| The 1000-stock universe was promoted after it scored best | Stage 1 | 500 stocks stays the primary universe; a 25 bp cost check for 1000 |
| Stage 1's panel runs used early stopping on 2018, not walk-forward, and only 4 investors | Stage 1 | Stage 2 uses strict walk-forward and 7 investors |
| Cash beat every strategy for the most cautious investors in stage 1's window, and no strategy clearly beats cash in stage 2's | Both stages | Stated; cash is a row in every table |
| Only surviving companies are in the price data; the 37 stocks were picked today as large firms | Both stages | Not fixable with this data; stated |
| A flat 10 bp cost is optimistic for less liquid stocks | Both stages | The 25 bp check **[pending]** |
| Results so far are from one seed | Stage 2 previews | Final runs use 3 seeds **[pending]** |

## 11. Open items

| Item | What it answers |
|---|---|
| News and earnings separately, and with 3 seeds | Is "no benefit for the portfolios" stable, and does either input matter alone? |
| Final 3-seed runs with ablations, 500 and 1000 stocks | Stable numbers; the effect of each input and of the gate |
| 1000 stocks with 25 bp cost beyond the top 500 | Is the 1000-stock result an artefact of cheap small-stock trading? |
| Test years 2021-2023, once, after pre-registration | Does any of this hold out of sample? |
| Teammate's smaller network, run in this pipeline | A size ablation on equal terms |

## 12. Conclusion

The original idea, FinBERT sentiment and earnings feeding a deep model that predicts stocks, is not new, and on
our data its return predictions are too weak to earn money after costs. News and earnings sharpen the risk
forecast, but the portfolios do as well on prices alone. What is new is the policy around the
forecasts: one model that serves many investors and guarantees that their portfolios are ordered by caution, that
their loss limits are respected, and that a forecast without skill is almost never used.

With those guarantees the policy matches the strongest fair baseline on average and is clearly safer for cautious
investors. Deep learning earns its place in the risk forecast, not the return forecast. The honest claim is
therefore not higher profit. It is the same performance with guarantees no compared method has, shown under an
evaluation that corrects the flaws of our earlier one.

**[pending]** This conclusion is provisional until the final runs and the test years are in.

## 13. Use of AI tools

[To be written by the authors.]
