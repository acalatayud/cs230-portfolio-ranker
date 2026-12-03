# Goal-consistent portfolios for many investors, with deep forecasts from news and earnings

> **Read this first.** Stage 2 has two sets of numbers, both with 3 seeds on 500 and 1000 stocks.
> - **Development**, 2015-01 to 2020-06 (`experiments/v2_dev_500`, `v2_dev_1000`, `v2_dev_1000_cost25`): used
>   to make design decisions. Section 8.
> - **Test**, 2021-01 to 2023-12 (`experiments/v2_test_500`, `v2_test_1000`): run once, after the design and the
>   primary comparison were fixed in `experiments/PREREGISTERED.md`. Section 9.
>
> Where the two disagree, the test is the one to trust.

## 1. Summary

- **Question.** Can one model recommend a weekly stock portfolio for investors with different goals (risk aversion,
  loss aversion, loss limits), using news sentiment (FinBERT) and earnings releases, and do better than the
  Markowitz baseline and published deep-learning portfolios?
- **Short answer.** One model can serve all the investors, with a consistency guarantee no other method here
  has. News and earnings make the risk forecast more accurate (11 of 12 years) but do not improve the
  portfolios significantly. The policy matches the strongest Markowitz baseline and does not beat it
  significantly. On the test years every stock strategy, ours included, lost to cash.
- **What we built.** Three deep learning parts and a policy on top of them:
  - a pretrained language model (FinBERT), used frozen, that scores 1.49 million news headlines;
  - two GRU forecasters, for risk and for returns, on 60 days of prices and news plus weekly earnings
    features, chosen over an LSTM, a Transformer and a 1D CNN (section 8.1);
  - a small policy network trained end to end on the investors' own utility, by backpropagating through
    13-week simulations with trading costs;
  - a fixed structure around that network (one shared stock mix, and a share invested per investor that can
    only fall with caution) that gives three guarantees by construction.
- **What we found.**
  - **The guarantee holds out of sample.** The policy is the only method with no consistency violations: 0% in
    every run. Markowitz and DeepPPP break the strict, stock-by-stock version in 85-100% of cases, and the
    looser version on portfolio risk in 0-13% (sections 8.4 and 9.4).
  - **The pre-registered comparison is positive but not significant.** On the test years, the policy's
    structure without training scores +1.1 %/yr [-0.8, +3.1] above the strongest Markowitz baseline on 500
    stocks, and -0.7 [-3.9, +3.2] on 1000. On the development years it was +1.2 and +2.6. The larger gain for
    cautious investors seen in development did not repeat.
  - **The trained policy is ahead of every Markowitz version in all four runs.** On the test years its lead
    over the strongest one is +2.8 [+0.4, +5.4] on 500 stocks and +3.3 [-0.1, +7.4] on 1000. This was registered
    as a secondary result. On 500 stocks the lead comes almost entirely from 2023 (section 9.3).
  - **Whether training helps depends on the period.** Trained scored below the untrained structure in
    development (-0.6, -1.1) and above it on the test (+1.6 [+0.2, +3.4], +4.0 [+1.7, +6.4]). The trained
    policy holds less stock, which cost a little in 2015-2020 and paid in 2021-2023.
  - **No stock strategy beat cash on the test years.** Cash scored +2.2; ours -4.5; Markowitz -5.4 to -10.6.
    DeepPPP with our added cash share scored -2.3 and -1.1, above ours, within noise.
  - **The deep risk forecaster** beats the classical HAR model in 12 of 12 years, the three test years
    included. But a more accurate forecast did not mean better portfolios: on the test years, Markowitz with
    it did no better than with the simple Ledoit-Wolf estimate.
  - **The deep return forecaster** has small skill and loses money after trading costs in both periods.
  - **FinBERT news and earnings** make the risk forecast more accurate. Almost all of that gain is in weeks
    with an earnings release (8% of stock-weeks); stocks with news gain no more than stocks without, so the
    earnings calendar is doing the work, not the sentiment (section 9.7). Their effect on the portfolios is
    small and mixed. As inputs to the policy, earnings helped on the test (+0.9) and news did not. Through the
    forecasts, a run added after the test (post-hoc, section 9.8) shows no difference in development and a
    gain of about 1 to 3 %/yr on the test years, not tested for significance.
  - **The skill gate** protects Markowitz from a weak return forecast. Inside our own policy it has no effect.
  - The large gains reported in stage 1 did not survive a corrected protocol and fair baselines.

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

| | Stage 1 | Stage 2 ("v2") |
|---|---|---|
| Inputs | Prices only: 11 ranked stock signals, 4 market indicators | Prices + FinBERT news + earnings |
| Training | 2010-2017 (history from 2005), dev year 2018 | Retrained every January on all earlier years |
| Evaluation | Validation 2019-01 to 2020-06, 76-77 weeks | Development 2015-01 to 2020-06, 286 weeks |
| Investors | 8, including one with stock exclusions (ESG) | 7 (the panel has no sector tags for exclusions) |
| Test years 2021-2023 | Not used | Run once, after pre-registration (154 weeks) |

**Timing rules, so no input sees the future.** News dated day D counts from the next trading day. Earnings
released after 16:00 New York time count from the next day. Earnings surprise counts from the day after the
filing. Holding periods end at the next decision, so holiday weeks have 4 days.

**Known limits of the data.** The stock list comes from companies that exist today (survivorship bias). EDGAR's
industry codes are current, not historical. News coverage is thinner before 2013 and for smaller stocks.

## 3. How results are measured

- **Investors.** Seven: risk aversion gamma = 3, 9, 18, 35; gamma = 5 and 26, which the model never trains on; and
  a loss-averse investor (gamma = 9, extra penalty on losses, kappa = 0.1).
- **Score.** Each week `U = return - gamma/2 * return^2 - kappa * loss - cost * turnover`, with 10 bp trading cost
  and at most 10% in one stock. **CE = 52 x average U**, in % per year: the guaranteed return the investor would
  accept instead of the strategy. Cash scored +1.1 %/yr over the development period and +2.2 over the test
  years.
- **Comparison.** Differences on the same weeks, with a 95% interval from a paired 4-week block bootstrap, and
  Holm correction across the seven investors.
- **Optimizing and satisficing metrics.** Average CE over the seven investors is the one number we try to
  raise. Two conditions must simply hold: no consistency violations, and loss-limit breaches within the
  allowed rate.
- **Forecast accuracy.** *Rank IC* is the correlation between the forecast's ranking of stocks and the ranking
  that came true, from -1 to 1. *QLIKE* is the standard loss for variance forecasts,
  `log(forecast) + realized / forecast`; lower is better, and it punishes forecasting too little risk more
  than too much.
- **Splits.** The forecasters train on all weeks up to two years before the forecast year, use the year before
  it for early stopping, and are scored on the forecast year. For the whole system, 2015-2020 is the
  development set and 2021-2023 the test set.
- **Other measures.** Loss-limit breaches, turnover, drawdown, CE by year.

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
| Return forecaster | Same network, two outputs. Target: return minus market and industry moves, scaled by volatility, over 1 week and 4 weeks. Loss: minus the correlation (Pearson) between forecast and target within each week. |
| Skill gate | A sequential test on the forecast's weekly rank IC (section 6.3). |
| Policy, structure | A cost-aware Markowitz mix built with the deep risk forecast, shared by all investors. Each investor's share invested follows Merton's rule: the mix's expected excess return over its forecast variance, divided by gamma, reduced for loss aversion and capped at 100%. No-trade bands, and a controller that caps exposure after losses. Nothing here is trained. |
| Policy, trained ("certified ranker", 760 parameters) | The same structure with learned adjustments: a linear tilt of the mix over 18 stock features, a share-invested network (8 -> 32 -> 3) and a band network (8 -> 32 -> 2). Trained on 13-week simulations of each investor's utility; epochs chosen walk-forward. |

We report the policy both ways. The guarantees come from the structure, so they hold with and without training.

**Training settings.**

| | Forecasters | Policy |
|---|---|---|
| Optimizer | AdamW, learning rate 1e-3, weight decay 1e-4, gradient clipping at 1.0 | Adam, gradient clipping at 1.0. Loss: minus the investors' average CE, plus a penalty for moving the mix away from the Markowitz mix |
| Batch | 4 whole weeks (up to 4,000 stock-weeks) | 16 simulated 13-week stretches, 30 steps per epoch |
| Stopping | At most 30 epochs; stops after 4 epochs without improvement on the previous year | 0 to 8 epochs, chosen by walk-forward over the 3 previous years |
| Regularization | Dropout 0.1; inputs standardized with training weeks only | Adjustments start at zero, so 0 epochs is the untrained structure |
| Seeds | 3, forecasts averaged | 3, portfolios averaged |
| Refit | Every January, on earlier years only | Every January, on earlier years only |

None of these was tuned on the test years. The encoder (GRU) was chosen from a comparison of four
architectures, and the learning rate was checked once, both before stage 2 (section 8.1). The stage 2
settings themselves were not searched.

**Why this shape.** The forecasters learn from about 1000 stocks x 450 weeks, so capacity goes there. The policy
sees a few hundred weeks, so it is tiny, and its fixed structure is what makes the guarantees hold.

### 4.2 Baselines

| Baseline | What it is |
|---|---|
| All cash; SPY + cash | Sanity checks |
| Markowitz, Ledoit-Wolf | The baseline we started from |
| Markowitz + HAR risk | Classical risk forecast |
| **Markowitz + deep risk** | **The strongest baseline on the development years, and the registered opponent: it uses our own risk forecaster** |
| Markowitz + deep risk + deep returns | Also uses our return forecaster (ungated, and gated) |
| DeepPPP (Simon, Weibels and Zimmermann, Management Science 2026; working paper 2023) | Deep Parametric Portfolio Policies: a network tilts an equal-weight portfolio by stock characteristics, trained on the investor's utility, one network per investor. Our reimplementation, not the authors' code. As published it is always fully invested. |
| DeepPPP + cash | Our extension: the same with a learned cash share, so the comparison is not decided by cash alone |
| DLPO (Zhang, Zohren and Roberts 2020) | LSTM portfolio trained on the Sharpe ratio; our reimplementation; stage 1 only, since it needs a fixed stock list |

## 5. What we tried, in order

Steps 1-10 are stage 1; steps 11-19 are stage 2. Results in steps 11-18 are from the development years.

| # | What we tried | Universe | Result | Kept? |
|---|---|---|---|---|
| 1 | Return forecasters: Ridge, gradient-boosted trees, LSTM (3 seeds), ensemble | 37 stocks | Validation rank IC about 0: they fit noise | No |
| 2 | HAR risk model | 37 stocks | Volatility rank IC 0.48 against 0.43 for trailing volatility | Yes, as the reference |
| 3 | Baseline ranker (`ranker_v0`), rerun | 500 stocks | CE -8.5 / -40.2 / -65.6 / -84.3; turnover 58-82% a week. Its 10% cap was only a training penalty: over 10% in one stock in 74% of weeks for gamma = 3 | No (cap bug fixed in the main repo) |
| 4 | Ranker v1: FiLM goal conditioning, attention across stocks, consistency by penalty, learned trade gate | 37 stocks | Significantly worse than the baseline for 4 of 8 investors; 2.3% violations; the trade gate collapsed to all cash | No |
| 5 | **Certified ranker**: consistency and loss limits by construction | 37 stocks | 0% violations (baseline 17.5%); removing the loss-limit controller cost 5-8 %/yr; turnover too high at 16% | **Yes** |
| 6 | More history (from 2005), risk-miss input, linear or attention mix | 37 stocks | Dev loss improved (0.083 -> 0.055), validation did not; the untrained structure was best | Linear mix kept |
| 7 | Walk-forward selection instead of one dev year | 37 stocks | Better for 6 of 8 investors; it chooses 1 epoch | Yes |
| 8 | Turnover diagnosis, then a cost-aware stock mix | 37 stocks | About 90% of turnover came from the shared mix changing. With the cost-aware mix: turnover 16% -> 4%, CE +2.7 [+0.1, +6.1] over the cost-free version | Yes |
| 9 | Published methods reimplemented: DeepPPP (Simon et al. 2026), LSTM portfolio DLPO (Zhang et al. 2020) | 37 stocks | Ours ahead in all 16 comparisons under the stage 1 protocol, where both were fully invested (see section 7) | Baselines kept, corrected in stage 2 |
| 10 | 100, 500 and 1000 stocks | panel | Ours highest at every size under the stage 1 protocol (section 7) | 500 and 1000 kept |
| 11 | **Review and corrected protocol** (section 7) | all | The stage 1 headline gains were inflated | Yes |
| 12 | FinBERT news and SEC earnings as inputs | panel | They improve the risk forecast in 8 of 9 years and not the return forecast. Removing either from the policy's own inputs changes its score by 0.1 %/yr (the risk forecast it uses is still trained with both) | Reported both ways |
| 13 | Deep risk forecaster (GRU) | 1000 stocks | Beats HAR in 9 of 9 years | **Yes** |
| 14 | Deep return forecaster v1 (raw return target) | 1000 stocks | Rank IC +0.012; made Markowitz 5.8 %/yr worse | Replaced |
| 15 | Deep return forecaster v2 (industry-neutral, 2 horizons) | 1000 stocks | Rank IC +0.020; made Markowitz 4.4 %/yr worse | Reported |
| 16 | **Skill gate** on the return forecast | 500 and 1000 stocks | Mixed: for Markowitz it halved the loss from the forecast on 1000 stocks (-4.1 to -2.2) and added to it on 500 (-0.2 to -1.5). No change to our policy's score | As a safeguard with a guarantee, not as a gain |
| 17 | Fair published baseline: DeepPPP with cash | panel | DeepPPP improves from -14.8 to -4.5 %/yr | Yes |
| 18 | **Ablations**: structure only, no gate, no news, no earnings, HAR risk, stage 1 inputs | 500 and 1000 stocks | The structure without training scores highest in both universes (+1.9 and +2.9) | Structure only pre-registered as the primary method |
| 19 | **Test years 2021-2023**, once, after pre-registration | 500 and 1000 stocks | Primary: +1.1 [-0.8, +3.1] on 500 stocks, not significant. The trained policy does better than the structure here. Nothing beats cash (section 9) | Reported as registered |

**Also done in stage 1:** ablations (no controller, no bands, cost-free mix, untrained, early-stopped on 2018),
3-seed averaging, and train / train-dev / dev diagnostics.

**Discussed but not done:** deep RL (PPO), a CNN on chart images, a pretrained sequence encoder, a capacity sweep
of the forecasters, other dropout values, fine-tuning FinBERT, the text of earnings calls (we use release
dates and earnings surprises only), monthly rebalancing, prices for 2024-2026. A size
ablation of the risk forecaster is the cheapest addition.

## 6. What is new

### 6.1 Consistency by construction (C1)

Every investor with the same allowed stocks holds the same mix; only the share invested differs, and it can only
fall as the investor gets more cautious. So a more cautious investor never holds more of any stock. Methods that
optimize each investor separately break this in 85-100% of investor pairs and weeks.

The idea that all investors should hold one risky mix and differ only in how much of it they hold is Tobin's
two-fund separation (1958). In theory Markowitz portfolios have this property; with trading costs, position
caps and learned parts they lose it. What is new here is that the architecture enforces it, so it holds under
costs, caps and training.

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

In practice the gate matters for Markowitz, which uses the return forecast directly. In our own policy it has
no effect: the trained policy with and without the gate scores the same in all four runs. The policy's weight
on the return forecast starts at zero and training is short (0 to 8 epochs), so it barely uses the forecast
either way.

### 6.4 One model for investors it never saw

The policy is evaluated on two investors (gamma = 5, 26) that the trained version never trains on. DeepPPP needs
one network per investor and is trained directly on those two.

## 7. Stage 1 results, and what the review found in them

**What stage 1 reported** (validation 2019-01 to 2020-06, 76-77 weeks; CE in % per year):

| 500 stocks | gamma = 3 | gamma = 9 | gamma = 18 | gamma = 35 | Average |
|---|---|---|---|---|---|
| Markowitz, equal returns (baseline) | 6.3 | -12.6 | -22.4 | -15.2 | -10.9 |
| DeepPPP, fully invested | 5.0 | -12.8 | -34.0 | -76.6 | -29.6 |
| Baseline ranker (`ranker_v0`) | -8.5 | -40.2 | -65.6 | -84.3 | -49.6 |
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
return forecasts do not pay.

## 8. Development results (3 seeds, 2015-01 to 2020-06, 286 weeks)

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

**Which architecture?** Four sequence encoders were compared in the main pipeline before stage 2, 3 seeds
each, on 500 stocks: trained on 2010-2017, early-stopped on 2018, scored on 2019-01 to 2020-06 (76 weeks).
Numbers are mean ± standard deviation over seeds (`scripts/architecture_table.py`,
`experiments/forecasters/architecture_comparison_*.csv`). These runs use that pipeline's losses (Gaussian
NLL for risk, squared error for returns), not the stage 2 ones.

| Risk forecaster, prices only | Parameters | Volatility rank IC | NLL (lower is better) |
|---|---|---|---|
| **GRU** | **38,914** | **0.586 ± 0.003** | -2.363 ± 0.011 |
| LSTM | 51,842 | 0.584 ± 0.003 | -2.364 ± 0.016 |
| Transformer | 71,490 | 0.575 ± 0.009 | -2.172 ± 0.124 |
| 1D CNN | 50,498 | 0.576 ± 0.009 | **-2.379 ± 0.024** |
| Trailing volatility (no network) | 0 | 0.541 | -2.263 |

| Return forecaster, prices only | Rank IC, training years | Rank IC, 2018 | Rank IC, 2019-2020 |
|---|---|---|---|
| GRU | 0.017 ± 0.001 | 0.028 ± 0.005 | 0.015 ± 0.004 |
| LSTM | 0.018 ± 0.002 | 0.031 ± 0.008 | 0.014 ± 0.007 |
| Transformer | 0.014 ± 0.003 | 0.017 ± 0.007 | 0.029 ± 0.007 |
| 1D CNN | 0.006 ± 0.010 | 0.032 ± 0.004 | 0.010 ± 0.029 |

- **Risk: the GRU.** It ranks volatility best, with the fewest parameters and the least spread over seeds. The
  LSTM ties it. The Transformer has the best loss on 2018 and the worst on 2019-2020, below even trailing
  volatility, and varies ten times more between seeds: it overfits. The CNN has the best NLL and a lower rank IC.
- **Returns: no architecture is reliably better.** The Transformer is last on 2018 and first on 2019-2020, so
  the order is noise; no weekly t-statistic reaches 2.
- **The return forecaster is limited by the signal, not by capacity.** Its rank IC on the training years
  (about 0.017) is as low as on later years. The network does not memorize the training data; there is little
  to learn. A bigger model would not fix that.
- **News in this earlier setup** (FinBERT in the 60-day sequence only, no earnings) changed the GRU's
  volatility rank IC from 0.586 to 0.580 ± 0.007 and its NLL from -2.363 to -2.380: no clear gain, which fits
  the error analysis in section 9.7.
- **Learning rate** (GRU, risk, one seed): 1e-3, 3e-4 and 1e-4 gave a volatility rank IC of 0.587, 0.597 and
  0.581. Stage 2 uses 1e-3 with a different schedule and did not repeat this check.
- **Training is short.** The dev loss is near its best after the first epoch and then moves within noise, so
  early stopping ends training after 6 to 16 epochs.

**Learning curves of the stage 2 forecasters.** The two GRUs, with news and earnings, retrained for forecast
year 2018 with early stopping switched off (1 seed, 15 epochs; `scripts/learning_curves.py`). This shows how
training behaves; its numbers are not the reported forecast scores, which average 3 seeds over 12 years.

![Training, early-stopping-year and forecast-year loss by epoch](figures/fig6_learning_curves.png)

- **Risk: low variance, and most of the learning is in the first epoch.** The loss on the training weeks and on
  the unseen forecast year fall together and stay 0.07 apart through 15 epochs (-5.39 and -5.32), with no
  sign of overfitting. The early-stopping year sits lower only because 2017 was an unusually calm year, and
  QLIKE depends on the level of volatility; compare the shapes, not the levels.
- **Returns: the problem is not overfitting, it is that the pattern does not carry over.** The correlation
  on the training weeks rises steadily (0.04 to 0.07), and the early-stopping year 2017 follows it closely
  (up to 0.065). On the forecast year 2018 it stays near 0.005 at every epoch. So the network fits a pattern
  that holds in the year right after training and is gone a year later. In course terms this is a mismatch
  between the dev and the target distribution, which no amount of regularization or capacity fixes. It is one
  year and one seed, so it shows the mechanism and not its size.
- **Early stopping does its job, on the data it sees.** For returns it keeps epoch 8, just before the
  early-stopping-year loss turns up while the training loss keeps falling. But the year it watches flatters
  the forecast: what it measures (0.065) is far above what the forecast year gets.

### 8.2 Strategies: average CE over the seven investors, % per year

| Strategy | 500 stocks | 1000 stocks | 1000 stocks, 25 bp cost beyond the top 500 |
|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 |
| SPY + cash | +0.3 | +0.3 | +0.3 |
| Markowitz, Ledoit-Wolf (baseline) | -1.8 | -2.2 | -2.3 |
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

Two measures, both as a share of investor pairs x weeks:
- **Per stock** (the strict one, and what C1 guarantees): the more cautious investor held more of some stock.
- **Portfolio risk** (the measure the baseline stage used): the more cautious investor's portfolio had the
  higher predicted variance.

| Strategy | Per stock, 500 | Per stock, 1000 | Portfolio risk, 500 | Portfolio risk, 1000 |
|---|---|---|---|---|
| **Ours, every version** | **0.0%** | **0.0%** | **0.0%** | **0.0%** |
| Markowitz versions | 94% | 94% | 0.3-4.9% | 0.0-6.4% |
| DeepPPP as published | 98.0% | 98.0% | 0.3% | 0.5% |
| DeepPPP + cash | 95.7% | 94.6% | 11.1% | 13.3% |

The other methods mostly keep total risk in the right order and still hand the cautious investor more of
individual stocks. Ours is at zero on both.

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

- **On these years, training the policy does not help.** The structure alone scores highest in both universes. Training makes
  the policy trade more (weekly turnover 7.9% against 3.3% for gamma = 9) and hold less stock (26% against 54%
  invested for gamma = 35). This matches stage 1.
- **No single policy input matters measurably.** Removing news, earnings or the gate changes the score by 0.1
  or less, with intervals of about +-0.8 around zero. "Without news" and "without earnings" remove those
  features from the policy only; the risk forecast it uses was still trained with both. Section 9.8 removes
  them from the forecasts too.
- **The structure carries the result.** With stage 1's simple inputs it still scores +1.0 and +1.8, where
  Markowitz with the same inputs scores -1.8 and -2.2.
- **The deep risk forecast helps Markowitz** (-2.2 with Ledoit-Wolf, -0.5 with HAR, +0.3 with deep risk on 1000
  stocks), though these steps are not significant on their own.

## 9. Test results (3 seeds, 2021-01 to 2023-12, 154 weeks)

Run once, after `experiments/PREREGISTERED.md` was committed. Every model was refit each January
on earlier years only, as in development. Nothing was changed after seeing these numbers. The
pre-registration wrote the period as 2021-01 to 2023-11; the frozen code evaluates every week the price data
allows, and the last one is 2023-12-15.

### 9.1 The pre-registered comparison

Registered in advance: the policy's structure without training, against Markowitz + deep risk, on the average
CE over the seven investors; 500 stocks primary, 1000 secondary. Expected: a positive difference, not
significant on average, larger for cautious investors.

| Difference in average CE, % per year | 500 stocks (primary) | 1000 stocks |
|---|---|---|
| **Structure only minus Markowitz + deep risk (primary)** | **+1.1 [-0.8, +3.1]**, p = 0.27 | -0.7 [-3.9, +3.2], p = 0.70 |
| Trained minus Markowitz + deep risk (secondary) | +2.8 [+0.4, +5.4], p = 0.03 | +3.3 [-0.1, +7.4], p = 0.09 |
| Trained minus structure only (secondary) | +1.6 [+0.2, +3.4] | +4.0 [+1.7, +6.4] |

- **Primary:** positive and not significant on 500 stocks, as expected. On 1000 stocks the sign flips, within
  noise.
- **The expected pattern across investors did not appear.** On 500 stocks the structure's gain is at the
  aggressive end (gamma = 3: +3.5 [-1.3, +8.4]; gamma = 5: +3.1 [-0.5, +6.7]) and about zero for the cautious
  investors (+0.1 to +0.4). No investor is significant after Holm correction.
- **Secondary:** the trained policy beats the same baseline, significantly on 500 stocks. It was not the
  primary method, so this is weaker evidence than a registered primary result would be. No single investor is
  significant after Holm correction (closest: gamma = 35 on 1000 stocks, +7.9 [+2.1, +14.1], p = 0.09).

### 9.2 Strategies: average CE over the seven investors, % per year

| Strategy | 500 stocks | 1000 stocks |
|---|---|---|
| All cash | **+2.2** | **+2.2** |
| SPY + cash | +1.7 | +1.7 |
| Markowitz, Ledoit-Wolf (baseline) | -6.6 | -5.4 |
| Markowitz + HAR risk | -8.2 | -9.4 |
| Markowitz + deep risk (the registered opponent) | -7.2 | -7.7 |
| Markowitz + deep risk + deep returns | -10.6 | -8.5 |
| Markowitz + deep risk + gated deep returns | -7.2 | -7.2 |
| Ours, structure only (primary) | -6.1 | -8.4 |
| Ours, trained | -4.5 | -4.4 |
| DeepPPP as published | -15.4 | -12.3 |
| DeepPPP + cash | -2.3 | -1.1 |

**By year** (average CE):

| | 500: 2021 | 2022 | 2023 | 1000: 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|
| All cash | +0.1 | +1.7 | +5.0 | +0.1 | +1.7 | +5.0 |
| SPY + cash | +8.7 | -14.4 | +11.2 | +8.7 | -14.4 | +11.2 |
| Markowitz + deep risk | +6.2 | -12.7 | -15.4 | +3.1 | -15.4 | -10.9 |
| Ours, structure only | +6.4 | -11.6 | -13.3 | +1.2 | -14.7 | -11.8 |
| Ours, trained | +6.8 | -11.5 | -8.8 | +2.8 | -10.6 | -5.2 |
| DeepPPP + cash | +4.0 | -14.5 | +3.8 | +3.0 | -11.2 | +5.1 |

- **Every stock-picking strategy lost in 2022 and again in 2023**, a year in which SPY rose. The Markowitz-style
  mixes, ours included, hold 30 to 100 stocks chosen for low risk; DeepPPP holds hundreds, close to equal weight, and
  recovered in 2023. We have not tested why the low-risk mixes fell; the 2023 rise was concentrated in a few
  very large stocks, which these mixes hold little of.
- **Against cash:** trained minus cash is -6.7 [-17.6, +4.4] and -6.6 [-13.4, +0.4]. Cash beats Markowitz +
  deep risk by 9.9 [+0.9, +19.5] on 1000 stocks.
- **Against DeepPPP + cash:** trained minus DeepPPP + cash is -2.1 [-8.9, +4.5] and -3.2 [-11.3, +5.7]. In
  development ours was ahead by 6 to 8. Against DeepPPP as published ours is ahead by +10.9 [+0.9, +22.7] and
  +8.0 [-4.9, +23.1].

### 9.3 By investor (500 stocks, CE in % per year)

| Investor | Markowitz + deep risk | Ours, structure only | Ours, trained | DeepPPP + cash | Structure only minus Markowitz |
|---|---|---|---|---|---|
| gamma = 3 | -5.9 | -2.4 | -2.3 | **+1.8** | +3.5 [-1.3, +8.4] |
| gamma = 5 (never trained on) | -6.8 | -3.6 | -3.5 | **+2.2** | +3.1 [-0.5, +6.7] |
| gamma = 9 | -6.6 | -6.9 | -6.6 | **-1.4** | -0.2 [-3.6, +2.9] |
| gamma = 18 | -7.2 | -7.1 | **-4.2** | -4.3 | +0.1 [-3.4, +3.7] |
| gamma = 26 (never trained on) | -6.2 | -6.0 | **-2.5** | -4.1 | +0.2 [-3.1, +3.6] |
| gamma = 35 | -4.6 | -4.2 | **-1.4** | -3.3 | +0.4 [-2.4, +3.1] |
| gamma = 9, loss-averse | -13.1 | -12.4 | -10.7 | **-7.1** | +0.8 [-2.4, +4.1] |

Cash (+2.2) is above every entry in this table.

**Why the trained policy did better here.** It holds less stock than the structure, most of all for cautious
investors, and that is where its gain is:

| Share invested, gamma = 35 | Markowitz + deep risk | Structure only | Trained |
|---|---|---|---|
| 500 stocks | 55% | 48% | 33% |
| 1000 stocks | 92% | 72% | 27% |

In 2015-2020 holding less cost the trained policy a little; in 2021-2023, when the stock mixes lost money, it
helped. So the test does not show that the trained policy picks better stocks. It shows that it is more
cautious, in a period that rewarded caution.

**Where the gain falls by year** (trained minus structure only, average CE):

| | 2021 | 2022 | 2023 |
|---|---|---|---|
| 500 stocks | +0.4 | +0.1 | +4.5 |
| 1000 stocks | +1.6 | +4.1 | +6.6 |

On 500 stocks almost all of it is 2023. For 2022 the walk-forward chose 0 epochs there, so the trained policy
was the untrained structure that year. On 1000 stocks the gain is in every year.

### 9.4 Guarantees out of sample

| | 500 stocks | 1000 stocks |
|---|---|---|
| **Consistency violations per stock, ours (every version)** | **0.0%** | **0.0%** |
| Markowitz versions | 85-94% | 94% |
| DeepPPP as published | 100.0% | 100.0% |
| DeepPPP + cash | 96.2% | 97.9% |
| **Consistency violations in portfolio risk, ours (every version)** | **0.0%** | **0.0%** |
| Markowitz versions | 0.0-1.1% | 0.0-4.1% |
| DeepPPP as published | 1.3% | 0.3% |
| DeepPPP + cash | 1.9% | 0.9% |
| **Weeks beyond the loss limit, ours** (range over investors) | 0-0.6% | 0-1.9% |
| Markowitz + deep risk | 0-1.9% | 0-3.2% |
| DeepPPP as published | 2.6-13.6% | 2.6-13.0% |

### 9.5 Skill gate

| Run | Gate open in 2021, 2022, 2023 | Markowitz with ungated returns | Gated | Without the return forecast |
|---|---|---|---|---|
| 500 stocks | 0, 0, 0% | -10.6 | **-7.2** | **-7.2** |
| 1000 stocks | 2, 87, 98% | -8.5 | **-7.2** | -7.7 |

On 500 stocks the gate never opened and saved Markowitz the 3.4 %/yr the forecast would have cost. On 1000
stocks it opened from 2022 and the gated version scored slightly above both others (+0.5 [-3.8, +5.1] over no
forecast: noise). For our own policy the gate again changes nothing.

### 9.6 Ablations of our policy (average CE, % per year)

| Variant | 500 stocks | 1000 stocks |
|---|---|---|
| Trained (full) | -4.5 | -4.4 |
| Trained, without the skill gate | -4.5 | -4.4 |
| Trained, without news | -4.2 | -3.7 |
| Trained, without earnings | -5.3 | -5.1 |
| Trained, HAR risk, no return forecast | -6.2 | -6.0 |
| Trained, prices only, Ledoit-Wolf risk (stage 1 inputs) | -4.6 | **-1.4** |
| Structure only (no training) | -6.1 | -8.4 |

- **What these rows remove.** "Without news" and "without earnings" drop those features from the policy's own
  inputs. The risk forecast was still trained with both; section 9.8 removes them there too.
- **Earnings helped:** the full policy is ahead of the one without earnings by +0.9 [+0.1, +1.8] and
  +0.8 [+0.1, +1.6]. In development the difference was zero.
- **News did not:** the policy without news is ahead by 0.2 [-0.1, +0.6] and 0.7 [+0.1, +1.3].
- **The simplest inputs did best on 1000 stocks:** prices only with Ledoit-Wolf risk scores -1.4, ahead of the
  full policy by 2.9 [-0.9, +7.5]. For Markowitz too, Ledoit-Wolf risk (-6.6, -5.4) scored above deep risk
  (-7.2, -7.7), within noise. Deep risk stayed ahead of HAR (-8.2, -9.4).

### 9.7 Forecasters on the test years (1000 stocks)

Scored after the test run from the saved forecasts (`scripts/score_forecasts_test.py`,
`experiments/forecasters/`). Nothing was retrained.

| | 2021 | 2022 | 2023 | Average | Development average |
|---|---|---|---|---|---|
| Volatility rank IC, GRU with news and earnings | **0.700** | **0.702** | **0.648** | **0.683** | 0.616 |
| Volatility rank IC, GRU on prices only | 0.691 | 0.699 | 0.623 | 0.671 | 0.601 |
| Volatility rank IC, HAR | 0.662 | 0.670 | 0.572 | 0.635 | 0.566 |
| Volatility rank IC, trailing volatility | 0.630 | 0.635 | 0.521 | 0.596 | 0.519 |
| QLIKE gain over HAR, GRU with news and earnings | 0.072 | 0.079 | 0.113 | 0.088 | 0.105 |
| QLIKE gain over HAR, GRU on prices only | 0.039 | 0.054 | 0.055 | 0.049 | 0.058 |
| Return rank IC | +0.023 | +0.056 | -0.014 | +0.021 | +0.020 |
| Return rank IC, industry-neutral | +0.054 | +0.023 | +0.023 | +0.033 | +0.037 |

- **The risk forecast held up.** The GRU has the lowest QLIKE in all three test years, so 12 of 12 overall, and
  news and earnings improve it in all three.
- **The return forecast is the same as before:** an IC near +0.02, negative in 2023, with a yearly t-statistic
  never above 1.4.
- **Better forecasts did not give better portfolios.** The risk forecast was as accurate on the test years as
  in development, yet Markowitz built on it scored below Markowitz with Ledoit-Wolf risk (section 9.6). So
  the losses of 2022 and 2023 are unlikely to come from misjudging risk; what does cause them is untested.

**Error analysis: where the risk forecast gains** (1000 stocks, 2012-2023, from the saved forecasts;
`scripts/error_analysis_forecasts.py`). The gain is the drop in QLIKE, averaged within the group each week,
with its standard error over weeks.

| Stock-weeks | Share | Gain from news and earnings (over the GRU on prices) | Gain of the GRU on prices over HAR |
|---|---|---|---|
| All | 100% | +0.045 ± 0.003 | +0.056 ± 0.006 |
| Earnings release during the week | 8% | **+0.604 ± 0.028** | +0.232 ± 0.028 |
| No earnings release | 92% | +0.002 ± 0.003 | +0.042 ± 0.006 |
| News in the last 5 days | 64% | +0.043 ± 0.003 | +0.057 ± 0.006 |
| No news in the last 5 days | 36% | +0.051 ± 0.004 | +0.056 ± 0.007 |
| Most traded third | 33% | +0.037 ± 0.003 | +0.054 ± 0.005 |
| Least traded third | 33% | +0.051 ± 0.004 | +0.061 ± 0.007 |
| Calmest third | 33% | +0.050 ± 0.004 | +0.046 ± 0.006 |
| Most volatile third | 33% | +0.037 ± 0.003 | +0.066 ± 0.007 |
| Development years | 75% | +0.047 ± 0.004 | +0.058 ± 0.008 |
| Test years | 25% | +0.039 ± 0.006 | +0.049 ± 0.006 |

- **Almost all of the gain from news and earnings is in earnings weeks.** In the 8% of stock-weeks with an
  earnings release the forecast improves by 0.60; in the other 92% the gain is zero within error.
- **Having news does not matter.** Stocks with headlines in the last 5 days gain no more than stocks without.
  So what helps is knowing that an earnings release is coming, which the model gets from last year's release
  date, and not the FinBERT sentiment.
- **The GRU itself gains everywhere**, in every group, and most in earnings weeks and for volatile stocks.
- **This fits the portfolio results.** A better forecast in 8% of stock-weeks is a real improvement in
  accuracy and too narrow to move a diversified weekly portfolio much.

### 9.8 Post-hoc: the whole system without news and earnings (500 stocks)

This run was added after the test results were seen, so it is exploratory and changes nothing in section 9.1.
The whole system was rerun on forecasts trained on prices only, with no news or earnings features in the
policy (`experiments/posthoc_price_dev_500`, `posthoc_price_test_500`; 3 seeds). Cash and Markowitz with
Ledoit-Wolf risk come out the same as in the main runs, as they should.

| Average CE, % per year | Development: with news and earnings | Development: prices only | Test: with news and earnings | Test: prices only |
|---|---|---|---|---|
| Markowitz + deep risk | +0.7 | +0.5 | -7.2 | -8.1 |
| Ours, structure only | +1.9 | +2.3 | -6.1 | -7.5 |
| Ours, trained | +1.3 | +2.0 | -4.5 | -7.3 |

- **Development: no difference.** The gaps are within 0.7 and go both ways.
- **Test: news and earnings helped by 0.9 to 2.8.** The cleaner figures are +0.9 and +1.4: on prices only the
  walk-forward chose 0 epochs in all three test years, so the trained row there is close to the structure.
- **Not tested for significance.** The two columns come from separate runs, so there is no interval on these
  gaps.
- **Consistency violations for ours stay at 0%** on both measures, and the skill gate never opened.
- **Again, a more accurate forecast did not mean a better portfolio.** On prices only, our policy with the
  simpler HAR risk forecast scored -3.6 on the test years, ahead of the version with the deep risk forecast
  by 3.7 [+0.3, +7.3].

### 9.9 Figures

![Our policy minus Markowitz + deep risk, with 95% intervals, in all four runs](figures/fig1_differences.png)

![CE by investor: development (1000 stocks) and test (500 stocks)](figures/fig2_by_investor.png)

![Consistency violations on the test years, both measures](figures/fig4_consistency.png)

![Share invested by investor on the test years](figures/fig5_invested.png)

## 10. What worked

- **Guarantees by construction.** Zero consistency violations in development and on the test years, on both
  measures. Every other method breaks the per-stock measure in 85-100% of cases and the portfolio-risk measure
  in 0-13%. Loss-limit breaches are at most 1.9% of weeks.
- **The policy against Markowitz.** The trained policy scored above every Markowitz version in all four runs
  (two universes, two periods); on the test years the lead over the strongest one is +2.8 [+0.4, +5.4] on 500
  stocks.
- **The pre-registered result came out as predicted on the primary universe:** positive, not significant.
- **Deep learning for risk forecasting.** The GRU beats HAR in 12 of 12 years, including the three test years,
  and news and earnings add to it in 11 of 12.
- **The skill gate as a safeguard.** On the 500-stock test it stayed closed for three years on a forecast that
  would have cost 3.4 %/yr.
- **Robust to costs.** The development lead is unchanged with 25 bp costs on the less liquid half.
- **A stricter evaluation.** Yearly retraining, fair baselines, look-ahead tests, and a test period run once
  against a comparison fixed in advance.

## 11. What did not work

- **Beating cash.** No strategy is significantly better than cash in development, and every stock strategy is
  below cash on the test years.
- **A significant lead for the pre-registered method.** +1.1 [-0.8, +3.1] on 500 stocks; -0.7 on 1000.
- **A stable answer on training the policy.** Worse than the untrained structure in development, better on the
  test. The difference is how much stock it holds, not which stocks.
- **The gain for cautious investors.** Significant in development on 1000 stocks (gamma = 35: +5.9), absent on
  the test for the structure.
- **Beating DeepPPP once it can hold cash.** Ahead by 6 to 8 in development, behind by 2 to 3 on the test;
  neither is significant.
- **Predicting weekly returns well.** Rank IC +0.020; the forecast cost Markowitz 4.4 %/yr on 1000 stocks in
  development, and 3.4 and 0.8 on the test.
- **Turning a better risk forecast into better portfolios.** Deep risk helped Markowitz in development and did
  not on the test, although the forecast itself was just as accurate there (section 9.7).
- **News, the original idea.** The risk forecast improves with news and earnings, but the error analysis
  puts the gain in earnings weeks and finds none from having news (section 9.7). In the portfolios the
  effect is not established: none in development, and a post-hoc gain of 1 to 3 %/yr on the test years that
  was not tested for significance (section 9.8). Earnings features in the policy helped a little on the test
  and not in development.
- **Bigger policy networks, consistency by penalty, a scalar trade gate, early stopping on one year.** All
  dropped (section 5).
- **The stage 1 headline.** It rested on a weak baseline, handicapped published baselines and three bugs.

### 11.1 Threats to validity

| Threat | What we did about it |
|---|---|
| The primary result is not significant | Reported with its interval; the claim is "matches the strongest Markowitz baseline, with guarantees it lacks" |
| The trained policy's significant test result was a secondary comparison | Reported as secondary; the primary was not switched after the test |
| "Structure only" was chosen as primary after it scored best among seven variants on the development years | Stated in the pre-registration; the test did not confirm it as the best variant |
| The trained policy's test lead comes from holding less stock in a falling period | Stated (section 9.3); the share invested is reported |
| On 500 stocks that lead comes almost entirely from one year, 2023 | The split by year is reported (section 9.3) |
| The forecasters never train on the most recent year, which is used only to decide when to stop | Stated; refitting on it afterwards might improve them and was not tried |
| The intervals cover week-to-week variation, not variation between training seeds | Stated; results are averages of 3 seeds, so the intervals are somewhat too narrow |
| The prices-only comparison was run after the test results were seen | Labelled post-hoc (section 9.8); no significance claimed |
| Results for several investors and universe sizes share one market path | Averages and per-year results reported; Holm correction across investors |
| Three test years, two of them bad for every stock mix | Results by year; cash and SPY are rows in every table |
| Development years were used to make design decisions | The test years were run once, after pre-registration |
| The 1000-stock universe was promoted after it scored best in stage 1 | 500 stocks is the primary universe |
| Only surviving companies are in the price data | Not fixable with this data; stated |
| DeepPPP is our reimplementation, on weekly data; the paper uses monthly | Stated; both the published form and a version with cash are reported |

## 12. Open items

| Item | What it answers |
|---|---|
| Why the low-risk stock mixes lost in 2023 | Whether the loss is the mix, the 10% cap, or the universe |
| An interval on the gap between the runs with and without news and earnings | Whether the post-hoc test-year gain in section 9.8 is more than noise |
| The text of earnings calls | Whether what is said on the call adds to release dates and earnings surprises |
| Teammate's smaller network, run in this pipeline | A size ablation on equal terms |

## 13. Conclusion

The original idea, FinBERT sentiment and earnings feeding a deep model that predicts stocks, is not new, and on
our data its return predictions are too weak to earn money after costs. News and earnings sharpen the risk
forecast, almost entirely in earnings weeks and through the earnings calendar, not the sentiment. Whether
that reaches the portfolios is not established: no difference in development, and a post-hoc gain on the
test years.

What we can stand behind is the policy's structure: one stock mix shared by all investors and a share invested
that falls with caution. It guarantees that portfolios are ordered by caution, and that held on three unseen
years with no violations, where Markowitz and DeepPPP violate it stock by stock almost always. It does this
at no measurable cost: the pre-registered comparison with the strongest Markowitz baseline is +1.1 %/yr [-0.8, +3.1], and the
trained version is ahead of every Markowitz version in every run.

What we cannot claim is that it makes money. In 2021-2023 every strategy that picks stocks lost to cash, ours
included, and DeepPPP with a cash share did better than ours. Whether to train the policy has no stable answer:
the two periods disagree, and the difference comes from how much stock it holds.

So the contribution is a guarantee and an honest evaluation, not a return: goal consistency by construction,
tested once against a comparison fixed in advance.

## References

- Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. arXiv:1908.10063.
- Brandt, M., Santa-Clara, P. and Valkanov, R. (2009). Parametric Portfolio Policies: Exploiting
  Characteristics in the Cross-Section of Equity Returns. Review of Financial Studies 22(9).
- Cho, K. et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine
  Translation. EMNLP. (The GRU.)
- Corsi, F. (2009). A Simple Approximate Long-Memory Model of Realized Volatility. Journal of Financial
  Econometrics 7(2). (HAR.)
- Dong, Z., Fan, X. and Peng, Z. (2024). FNSPID: A Comprehensive Financial News Dataset in Time Series. KDD.
- Gibbs, I. and Candès, E. (2021). Adaptive Conformal Inference Under Distribution Shift. NeurIPS.
- Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics
  6(2).
- Imaki, S. et al. (2021). No-Transaction Band Network: A Neural Network Architecture for Efficient Deep
  Hedging. arXiv:2103.01775.
- Künsch, H. (1989). The Jackknife and the Bootstrap for General Stationary Observations. Annals of Statistics
  17(3). (Block bootstrap.)
- Ledoit, O. and Wolf, M. (2004). A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices.
  Journal of Multivariate Analysis 88(2).
- Markowitz, H. (1952). Portfolio Selection. Journal of Finance 7(1).
- Merton, R. (1969). Lifetime Portfolio Selection under Uncertainty: The Continuous-Time Case. Review of
  Economics and Statistics 51(3).
- Patton, A. (2011). Volatility Forecast Comparison Using Imperfect Volatility Proxies. Journal of Econometrics
  160(1). (QLIKE.)
- Perez, E. et al. (2018). FiLM: Visual Reasoning with a General Conditioning Layer. AAAI.
- Shafer, G. (2021). Testing by Betting: A Strategy for Statistical and Scientific Communication. Journal of
  the Royal Statistical Society A 184(2).
- Simon, F., Weibels, S. and Zimmermann, T. (2026). Deep Parametric Portfolio Policies. Management Science.
  DOI 10.1287/mnsc.2025.00721. Working paper: CFR 23-01 (2023).
- Tobin, J. (1958). Liquidity Preference as Behavior Towards Risk. Review of Economic Studies 25(2).
- Ville, J. (1939). Étude critique de la notion de collectif. Gauthier-Villars.
- Waudby-Smith, I. and Ramdas, A. (2024). Estimating Means of Bounded Random Variables by Betting. Journal of
  the Royal Statistical Society B 86(1).
- Zhang, Z., Zohren, S. and Roberts, S. (2020). Deep Learning for Portfolio Optimization. Journal of Financial
  Data Science 2(4).
