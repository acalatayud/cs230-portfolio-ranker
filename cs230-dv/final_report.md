# Goal-consistent portfolios for many investors, with deep forecasts from news and earnings

Working report. Status: 2026-12-02.

> **Read this first.** The stage 2 numbers are from the final development runs: 3 seeds, 2015-01 to 2020-06,
> 500 and 1000 stocks (`experiments/v2_dev_500`, `v2_dev_1000`, `v2_dev_1000_cost25`). Still to come, and marked
> **[pending]**: the 2021-2023 test years.

## 1. Summary

- **Question.** Can one model recommend a weekly stock portfolio for investors with different goals (risk aversion,
  loss aversion, loss limits), using news sentiment (FinBERT) and earnings reports, and do better than the
  milestone's Markowitz baseline and published deep-learning portfolios?
- **What we built.** A policy with three guarantees that hold by construction: one shared stock mix, and a share
  invested per investor that can only fall with caution. It is fed by two deep forecasters (GRUs on prices,
  FinBERT news and earnings).
- **What we found.**
  - The policy is the only method with no consistency violations (0% against 94-98%).
  - Its structure alone, with the deep risk forecast and no training, is the best strategy we tested: +2.9 %/yr
    on average on 1000 stocks, against +0.3 for the strongest baseline. The difference is +2.6 [-0.5, +6.6]: not
    significant on average, but it holds in 6 of 6 years and is significant for the cautious investors
    (gamma = 35: +5.9 [+2.3, +9.8]).
  - Training the policy does not help. The trained version scores +1.8, trades twice as much and holds less
    stock.
  - The deep risk forecaster beats the classical HAR model in 9 of 9 years.
  - The deep return forecaster has real but small skill, and loses money after trading costs.
  - FinBERT news and earnings make the risk forecast more accurate, but the portfolios are no better with them.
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
- **Comparison.** Differences on the same weeks, with a 95% interval from a paired 4-week block bootstrap, and
  Holm correction across the seven investors.
- **Other measures.** Consistency violations, loss-limit breaches, turnover, drawdown, CE by year.

## 4. Approach

### 4.1 The system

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
          Policy
            one shared stock mix x a share invested per investor
            + no-trade bands + loss-limit controller
                       |
          A portfolio for each investor
```

| Part | Details |
|---|---|
| FinBERT | `ProsusAI/finbert`, pretrained, not fine-tuned. Score = P(positive) - P(negative) per headline. Features: 5-day sentiment, sentiment change, unusual news volume, has-news; market-wide sentiment and volume. |
| Earnings | Latest announcement return (3 days around the 8-K, minus SPY), days since it, standardized earnings surprise (SUE), announcement expected next week. |
| Risk forecaster | 2-layer GRU (64 units) over 60 days + 32-unit layer on 17 weekly features. Loss: QLIKE on realized variance. Refit every year; 3 seeds averaged. |
| Return forecaster | Same network, two outputs. Target: return minus market and industry moves, scaled by volatility, over 1 week and 4 weeks. Loss: minus the weekly rank correlation. |
| Skill gate | A sequential test on the forecast's weekly rank IC (section 6.3). |
| Policy, structure | A cost-aware Markowitz mix built with the deep risk forecast, shared by all investors. Each investor's share invested follows a fixed rule that falls with risk aversion and forecast risk. No-trade bands, and a controller that caps exposure after losses. Nothing here is trained. |
| Policy, trained ("certified ranker", 760 parameters) | The same structure with learned adjustments: a linear tilt of the mix over 18 stock features, a share-invested network (8 -> 32 -> 3) and a band network (8 -> 32 -> 2). Trained on 13-week simulations of each investor's utility; epochs chosen walk-forward. |

We report the policy both ways. The guarantees come from the structure, so they hold with and without training.

**Why this shape.** The forecasters learn from about 1000 stocks x 450 weeks, so capacity goes there. The policy
sees a few hundred weeks, so it is tiny, and its fixed structure is what makes the guarantees hold.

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

Steps 1-10 are stage 1; steps 11-18 are stage 2.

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
| 12 | FinBERT news and SEC earnings as inputs | panel | They improve the risk forecast in 8 of 9 years (1-seed comparison) and not the return forecast. Removing either from the policy changes its score by 0.1 %/yr | Reported both ways |
| 13 | Deep risk forecaster (GRU) | 1000 stocks | Beats HAR in 9 of 9 years | **Yes** |
| 14 | Deep return forecaster v1 (raw return target) | 1000 stocks | Rank IC +0.012; made Markowitz 5.8 %/yr worse | Replaced |
| 15 | Deep return forecaster v2 (industry-neutral, 2 horizons) | 1000 stocks | Rank IC +0.020; made Markowitz 4.4 %/yr worse | Reported |
| 16 | **Skill gate** on the return forecast | 500 and 1000 stocks | Mixed: for Markowitz it halved the loss from the forecast on 1000 stocks (-4.1 to -2.2) and added to it on 500 (-0.2 to -1.5). No change to our policy's score | As a safeguard with a guarantee, not as a gain |
| 17 | Fair published baseline: DeepPPP with cash | panel | DeepPPP improves from -14.8 to -4.5 %/yr | Yes |
| 18 | **Ablations**: structure only, no gate, no news, no earnings, HAR risk, stage 1 inputs | 500 and 1000 stocks | The structure without training scores highest in both universes (+1.9 and +2.9) | **Structure only is the headline** |

**Also done in stage 1:** ablations (no controller, no bands, cost-free mix, untrained, early-stopped on 2018),
3-seed averaging, and train / train-dev / dev diagnostics.

**Discussed but not done:** deep RL (PPO), a CNN on chart images, a pretrained sequence encoder, a capacity sweep
of the forecasters, other dropout values, fine-tuning FinBERT, monthly rebalancing, prices for 2024-2026. A size
ablation of the risk forecaster is the cheapest addition.

## 6. What is new

### 6.1 Consistency by construction (C1)

Every investor with the same allowed stocks holds the same mix; only the share invested differs, and it can only
fall as the investor gets more cautious. So a more cautious investor never holds more of any stock. Methods that
optimize each investor separately break this in 94-98% of investor pairs and weeks.

*Why it holds.* Each portfolio is `x_i * p`: a shared mix `p` times an exposure `x_i`. The exposure is monotone
in risk aversion and loss aversion, and the loss-limit caps are applied in order of caution. So `x_i <= x_j`
whenever investor `i` is more cautious than `j`, and then `x_i * p <= x_j * p` stock by stock.

### 6.2 Loss limits for every investor at once (C2)

An adaptive-conformal controller caps each investor's exposure after losses, applied in order of caution so C1
still holds. The share of weeks beyond the investor's loss limit `L` is at most
`alpha + (log(1/L) + eta) / (eta T)` for any sequence of returns, where `alpha` is the allowed breach rate and
`eta` the controller's step size.

*Why it holds.* The cap follows `theta <- min(0, theta + eta * (alpha - breach))`. Summing the updates over `T`
weeks bounds the number of breaches, and `theta` cannot fall far below `log L`, because an exposure of at most `L`
cannot lose more than `L`.

### 6.3 Skill gate (C3)

- Each finished week gives the forecast's rank IC, a number in [-1, 1].
- A running bet `M = prod (1 + lambda * IC)` tracks the evidence, with stakes set from earlier weeks only.
- The forecast is used only while `M >= 10`, scaled by its long-run IC shrunk toward zero.
- **Guarantee:** a forecast with no skill is ever used with probability at most 10% (Ville's inequality), with
  no assumption about return distributions.

Monitoring signals with CUSUM charts and testing risk forecasts with e-processes both exist in the literature. We
found no method that uses an anytime-valid test to admit a learned return forecast into a goal-consistent
portfolio policy; the claim is "to our knowledge", based on a short search.

### 6.4 One model for investors it never saw

The policy is evaluated on two investors (gamma = 5, 26) that the trained version never trains on. DeepPPP needs
one network per investor and is trained directly on those two.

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

**Before and after** (the trained ranker minus the Markowitz baseline, average CE):

| | Stage 1 | Stage 2 |
|---|---|---|
| 500 stocks | +16.3 [-7, 60] | +0.6 [-1.8, +3.4] |
| 1000 stocks | +24.1 [-9, 86] | +1.5 [-2.1, +6.4] |

The two columns differ in baseline (no risk forecast against our deep risk forecast), period (77 against 286
weeks), investors (4 against 7) and the bug fixes, so the drop cannot be assigned to one cause. What stage 1 got
right, and stage 2 confirms, is the design: guarantees by structure, the cost-aware mix, and the finding that
the risk forecast is useful while return forecasts and policy training are not.

## 8. Results (3 seeds, 2015-01 to 2020-06, 286 weeks)

### 8.1 Forecasters (1000 stocks, 2012-2020, out of sample every year)

| | Deep (ours) | HAR | Trailing volatility |
|---|---|---|---|
| Volatility rank IC, average | **0.616** | 0.566 | 0.519 |
| Volatility rank IC, range over years | **0.56-0.65** | 0.52-0.60 | 0.47-0.57 |
| Lowest QLIKE | **9 of 9 years** | 0 | 0 |

| Return forecaster | Average rank IC | Negative years | IC on the industry-neutral return |
|---|---|---|---|
| v1 (1 seed) | +0.012 | 2016, 2017 | not measured |
| v2 (3 seeds) | +0.020 | 2016, 2019 | +0.037, positive in 9 of 9 years |

The return forecast's yearly t-statistic is above 2 in only two years (2014, 2015).

**Do FinBERT news and earnings help the forecasts?** The same forecaster trained on prices only (9 weekly
features, no news in the 60-day sequence), 3 seeds:

| Forecast, average 2012-2020 | HAR | GRU, prices only | GRU, prices + news + earnings |
|---|---|---|---|
| Volatility rank IC | 0.566 | 0.601 | **0.616** |
| QLIKE (lower is better), gain over HAR | 0 | 0.058 | **0.105** |
| Return rank IC | n/a | +0.018 | +0.020 |
| Return rank IC, industry-neutral | n/a | +0.035 | +0.037 |

- **Risk: yes.** News and earnings improve the volatility forecast in 8 of 9 years (all but 2020). Of the deep
  model's gain over HAR, a little over half comes from the GRU on prices and the rest from news and earnings.
- **Returns: no.** The return forecast is as good without them.

### 8.2 Strategies: average CE over the seven investors, % per year

| Strategy | 500 stocks | 1000 stocks | 1000 stocks, 25 bp cost beyond the top 500 |
|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 |
| SPY + cash | +0.3 | +0.3 | +0.3 |
| Markowitz, Ledoit-Wolf (milestone) | -1.8 | -2.2 | -2.3 |
| Markowitz + HAR risk | -0.3 | -0.5 | -0.6 |
| Markowitz + deep risk (strongest baseline) | +0.7 | +0.3 | +0.1 |
| Markowitz + deep risk + deep returns | -0.2 | -4.1 | -5.0 |
| Markowitz + deep risk + gated deep returns | -1.5 | -2.2 | -2.7 |
| **Ours, structure only** | **+1.9** | **+2.9** | not run |
| Ours, trained | +1.3 | +1.8 | +1.6 |
| DeepPPP as published | -14.0 | -14.8 | -15.6 |
| DeepPPP + cash | -6.5 | -4.5 | -4.9 |

Differences in average CE, with 95% intervals:

| | 500 stocks | 1000 stocks |
|---|---|---|
| Structure only minus Markowitz + deep risk | +1.2 [-1.3, +4.1] | +2.6 [-0.5, +6.6] |
| Trained minus Markowitz + deep risk | +0.6 [-1.8, +3.4] | +1.5 [-2.1, +6.4] |
| Trained minus structure only | -0.6 [-1.8, +0.6] | -1.1 [-2.9, +0.9] |

With 25 bp costs for the less liquid half, the trained policy's lead is unchanged: +1.5 [-2.1, +6.4]. The
1000-stock result does not come from trading small stocks cheaply.

**By year** (1000 stocks, average CE):

| | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 (to June) |
|---|---|---|---|---|---|---|
| Markowitz + deep risk | -7.0 | +9.6 | +10.0 | -11.2 | +10.5 | -20.9 |
| Ours, structure only | -4.9 | +11.7 | +11.5 | -9.4 | +13.9 | -14.0 |
| Ours, trained | -4.5 | +9.9 | +7.1 | -8.0 | +11.1 | -12.1 |

The structure alone is ahead of the baseline in all six years; the trained policy in five.

### 8.3 By investor (1000 stocks, CE in % per year)

| Investor | Markowitz + deep risk | Ours, structure only | Ours, trained | DeepPPP + cash | Structure only minus Markowitz |
|---|---|---|---|---|---|
| gamma = 3 | **+9.7** | +8.4 | +7.4 | +2.2 | -1.3 [-7.8, +5.8] |
| gamma = 5 (never trained on) | **+7.1** | +6.2 | +5.8 | -0.7 | -0.9 [-5.5, +5.3] |
| gamma = 9 | +2.0 | **+4.6** | +3.1 | -4.4 | +2.6 [-1.2, +7.8] |
| gamma = 18 | -1.8 | **+2.0** | +0.2 | -8.6 | +3.9 [+0.9, +7.0] |
| gamma = 26 (never trained on) | -4.5 | **-0.0** | -0.6 | -6.8 | +4.5 [+1.3, +7.8] |
| gamma = 35 | -6.8 | **-0.9** | -1.5 | -6.9 | +5.9 [+2.3, +9.8] |
| gamma = 9, loss-averse | -3.6 | **-0.1** | -1.9 | -6.4 | +3.5 [-0.7, +9.2] |

After Holm correction across the seven investors, the gain is significant at 5% for gamma = 35 (p = 0.03) and
close for gamma = 18 and 26 (p = 0.06). On 500 stocks the same pattern appears but no single investor is
significant.

For gamma = 35:

| | Return, % a year | Volatility | Weeks beyond the loss limit | Maximum drawdown |
|---|---|---|---|---|
| Markowitz + deep risk | 2.2 | 8.4% | 4.2% | 13.3% |
| Ours, structure only | 4.4 | 6.3% | 2.8% | 10.1% |
| Ours, trained | 1.8 | 4.3% | 1.7% | 6.6% |

No strategy beats cash (+1.1) for the two most cautious investors over this period.

### 8.4 Consistency violations

Share of investor pairs x weeks where the more cautious investor held more of a stock:

| Strategy | 500 stocks | 1000 stocks |
|---|---|---|
| **Ours, every version** | **0.0%** | **0.0%** |
| Markowitz, every version | 94% | 94% |
| DeepPPP as published | 98.0% | 98.0% |
| DeepPPP + cash | 95.7% | 94.6% |

### 8.5 Skill gate

Share of weeks open, by year 2015-2020, and what the gate did to Markowitz + deep risk + deep returns:

| Run | Gate open | Ungated | Gated | Without the return forecast |
|---|---|---|---|---|
| 1000 stocks | 51, 65, 90, 100, 96, 96% | -4.1 | **-2.2** | +0.3 |
| 500 stocks | 15, 40, 19, 19, 4, 0% | **-0.2** | -1.5 | +0.7 |
| 1000 stocks, prices only (1 seed) | 0, 25, 0, 8, 0, 0% | -1.5 | **-0.0** | +0.9 |

The gate helped in two runs and hurt in one. On 500 stocks it was mostly closed in 2015, when the forecast
worked, and open for 40% of 2016, when it failed: a test that waits for evidence reacts late. In every run the
baseline is best with no return forecast at all. For our own policy the gate changes nothing (difference 0.0).

### 8.6 Ablations of our policy (average CE, % per year)

| Variant | 500 stocks | 1000 stocks |
|---|---|---|
| **Structure only (no training)** | **+1.9** | **+2.9** |
| Trained, without earnings | +1.5 | +1.9 |
| Trained (full) | +1.3 | +1.8 |
| Trained, without the skill gate | +1.3 | +1.8 |
| Trained, without news | +1.2 | +1.7 |
| Trained, HAR risk, no return forecast | +1.0 | +1.3 |
| Trained, prices only, Ledoit-Wolf risk (stage 1 inputs) | +1.0 | +1.8 |
| Markowitz + deep risk (strongest baseline) | +0.7 | +0.3 |
| Markowitz, Ledoit-Wolf | -1.8 | -2.2 |

Every variant of our policy has 0% consistency violations, and every variant is ahead of every Markowitz
version in both universes.

- **Training the policy does not help.** The structure alone scores highest in both universes. Training makes
  the policy trade more (weekly turnover 7.9% against 3.3% for gamma = 9) and hold less stock (26% against 54%
  invested for gamma = 35). This matches stage 1.
- **No single input matters measurably.** Removing news, earnings or the gate changes the score by 0.1 or less,
  with intervals of about +-0.8 around zero.
- **The structure carries the result.** With stage 1's simple inputs it still scores +1.0 and +1.8, where
  Markowitz with the same inputs scores -1.8 and -2.2.
- **The deep risk forecast helps Markowitz** (-2.2 with Ledoit-Wolf, -0.5 with HAR, +0.3 with deep risk on 1000
  stocks), though these steps are not significant on their own.

## 9. What worked

- **Guarantees by construction.** Zero consistency violations on real data, at no cost in score.
- **The structure.** One shared cost-aware mix, a share invested that falls with caution, no-trade bands and the
  loss-limit controller. It is ahead of the strongest baseline in 6 of 6 years on 1000 stocks.
- **Deep learning for risk.** The GRU beats HAR every year.
- **Serving cautious investors.** The lead grows with caution: -1.3 at gamma = 3 to +5.9 at gamma = 35, and it
  is significant at the cautious end.
- **Robust to costs.** The lead is unchanged with 25 bp costs on the less liquid half.
- **A stricter evaluation.** 286 weeks with yearly retraining, fair baselines, and look-ahead tests.

## 10. What did not work

- **Predicting weekly returns well.** The best model has rank IC +0.020 and costs Markowitz 4.4 %/yr on 1000
  stocks after 10 bp costs. Behind the gate it still costs 2.5.
- **Training the policy.** 760 parameters trained on each investor's utility score 0.6 to 1.1 %/yr below the
  same structure left untrained. The deep learning that works is the risk forecaster.
- **A significant lead on average.** +2.6 [-0.5, +6.6] on 1000 stocks and +1.2 [-1.3, +4.1] on 500.
- **The skill gate as a way to improve results.** It helped Markowitz in two runs and hurt in one. It never
  changed our own policy's score.
- **Aggressive investors.** Markowitz + deep risk is ahead for gamma = 3 and 5, within noise.
- **Beating cash clearly.** No strategy is significantly better than cash over the development period.
- **Bigger policy networks, consistency by penalty, a scalar trade gate, early stopping on one year.** All
  dropped (section 5).
- **The milestone-stage headline.** It rested on a weak baseline, handicapped published baselines and three bugs.
- **News and earnings, the original idea.** They improve the risk forecast's accuracy, but not the return
  forecast and not the portfolios. On this data, FinBERT sentiment and earnings surprises add no measurable
  value for investors beyond what prices already carry.

### 10.1 Threats to validity

| Threat | What we did about it |
|---|---|
| The lead over Markowitz is not significant on average | Reported with intervals; the claim on average is "matches", and "beats" only for cautious investors |
| "Structure only" became the headline after it scored best among seven variants on the development years | Stated; it was also best in stage 1 on 37 stocks and in the 1-seed previews; the test years will check it |
| Results for several investors and universe sizes share one market path | Averages and per-year results reported; Holm correction across investors |
| The period includes the March 2020 crash, which favours strategies that hold less stock | 286 weeks instead of 77; results by year; the structure leads in every year, not only 2020 |
| Development years were used to make design decisions | The 2021-2023 test years are untouched and will be run once after pre-registration **[pending]** |
| The 1000-stock universe was promoted after it scored best in stage 1 | 500 stocks stays the primary universe; the 25 bp check holds |
| No strategy clearly beats cash for the most cautious investors | Stated; cash is a row in every table |
| Only surviving companies are in the price data | Not fixable with this data; stated |
| DeepPPP is our reimplementation, on weekly data; the paper uses monthly | Stated; both the published form and a version with cash are reported |

## 11. Open items

| Item | What it answers |
|---|---|
| Test years 2021-2023, once, after pre-registration | Does any of this hold out of sample? |
| Portfolios built on the 3-seed prices-only forecasts | The portfolio comparison without news and earnings is still from 1 seed (section 8.5); the policy's "without news" and "without earnings" ablations are 3-seed |
| Teammate's smaller network, run in this pipeline | A size ablation on equal terms |

## 12. Conclusion

The original idea, FinBERT sentiment and earnings feeding a deep model that predicts stocks, is not new, and on
our data its return predictions are too weak to earn money after costs. News and earnings sharpen the risk
forecast, but the portfolios do as well without them.

What works is simpler: a deep risk forecast, one stock mix shared by all investors, and a share invested that
falls with caution. That structure guarantees that portfolios are ordered by caution and that loss limits are
respected, and it needs no training. It matches the strongest fair baseline for aggressive investors, beats it
for cautious ones, and is ahead in every development year. Training a network on top of it, adding a return
forecast, and adding news and earnings each made no measurable difference or a small one for the worse.

So deep learning earns its place in the risk forecast, and the contribution of the policy is its structure and
guarantees, shown under an evaluation that corrects the flaws of our earlier one.

**[pending]** This conclusion is provisional until the test years are in.

## 13. Use of AI tools

[To be written by the authors.]
