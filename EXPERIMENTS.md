# Experiments after the milestone

Work done on 2026-11-27 and 2026-11-28 on branch `ac-experiments` (from `main` at `e1ecf14`), on the 500-stock
pipeline in `src/`. This file records every experiment, its result and where the numbers come from. The final
report is due 2026-12-04; the 2021–2023 test set has not been touched.

## How to read the numbers

- **Investor score and CE.** `U = Σ_d R_d − γ/2 Σ_d R_d² − cost × turnover` per week; CE = 52 × mean(U), in % per
  year. Four investors: γ = 3, 9, 18, 35. Cost 10 bp, at most 10% in one stock.
- **Main baseline.** `plugin_gru_news_risk`: Markowitz with equal expected returns and the GRU+news risk
  forecasts. It is unchanged from the milestone, by decision (section 13).
- **Splits.** Train 2010-01-08 to 2017-12-22 (416 weeks; the rankers fit on 374 and hold out a random 42 as
  *train-dev*), dev 2018 (51 weeks), validation 2019-01-04 to 2020-06-12 (76 weeks), test 2021–2023 (151 weeks).
- **Two ways of scoring a ranker.** *Baseline's holdings*: the ranker is given the baseline's holdings, as in
  training; available on all four splits and used for the learning curves. *Own holdings*: the backtest, where
  the ranker carries its own portfolio; run on dev and validation; this is the number to report.
- **Differences** are CE minus the main baseline in pp/yr, with 95% intervals from a paired 4-week block
  bootstrap (2,000 resamples) on the seed-mean ranker. Seeds 0, 1, 2 unless stated.
- **Scripted or not.** Sections marked *(interactive)* were computed in one-off analyses that are not saved as
  scripts; everything else is reproduced by step 8 of `run_all.sh`.

## 1. Summary

| # | Question | Answer |
|---|---|---|
| 2 | Why did the milestone ranker lose 47–103 pp/yr? | An unenforced 10% cap and a cash head that extrapolated in March 2020; not turnover or the holdings mismatch |
| 4 | Does the ranker beat the baseline once constrained? | No: early stopping keeps the untrained model; it equals the baseline |
| 5 | Do bigger or smaller networks help? | Smaller ones stop overfitting; none gains more than about +2 pp/yr on held-out data; the residual MLP is worst |
| 6 | Linear ranker on its own holdings | A tie: every interval includes zero |
| 7 | What do the Table 1 features predict? | Risk well (rank correlation 0.4–0.5), returns barely (about 0.02) |
| 8 | Raw price windows instead of calculated features? | No gain for the risk or the return model, GRU or CNN |
| 10 | Where is the CE? | In the share held in stocks, not the stock mix |
| 11 | Goal-conditioned exposure rule | Beats the baseline for γ=35: +6.3 [+0.5, +15.6] pp/yr over 127 held-out weeks |
| 12 | Loss-averse investors | Larger gains: γ=35 +12.9 [+2.5, +29.3]; γ=18 +7.2 [+0.7, +16.1] with the linear mix |
| 13 | Why does exposure matter? | The baseline underestimates the variance of the portfolios it picks by 1.5–1.7× on train, 2–3.7× later |
| 14 | Next lead | The baseline's recent risk miss predicts its next one; not built yet |

## 2. Why the milestone ranker failed *(interactive, on the saved checkpoints)*

The milestone (finding 5) blamed turnover, the holdings mismatch and in-sample risk forecasts. Decomposing the
validation backtest of `ranker_sigma_gru_news` (mean of 3 seeds) shows the loss is risk and return, not cost:

| γ | Strategy | CE | Return | Variance penalty | Cost | Turnover / week |
|---|---|---|---|---|---|---|
| 3 | Main baseline | 12.85 | 20.77 | 7.69 | 0.24 | 5% |
| 3 | Milestone ranker | −34.42 | −15.89 | 16.22 | 2.32 | 45% |
| 9 | Main baseline | −5.22 | 6.70 | 11.65 | 0.27 | 5% |
| 9 | Milestone ranker | −61.80 | −16.21 | 43.26 | 2.33 | 45% |
| 18 | Main baseline | −7.47 | 4.59 | 11.81 | 0.25 | 5% |
| 18 | Milestone ranker | −83.09 | −12.89 | 67.89 | 2.30 | 44% |
| 35 | Main baseline | −10.23 | −0.02 | 10.00 | 0.21 | 4% |
| 35 | Milestone ranker | −112.95 | −11.73 | 99.34 | 1.88 | 36% |

Given the baseline's holdings, exactly as in training, the ranker is just as bad on validation, so the holdings
mismatch is not the cause. Two specific failures are:

- **The 10% cap was a soft penalty in training and absent from the backtest.** On 2020-02-28 the ranker put 92%
  (γ=9) and 78% (γ=35) into one stock; that week cost −34% and −75% utility.
- **The cash head extrapolated.** The SPY-volatility input reached +12 training standard deviations in March
  2020 (training maximum +5). For γ=35 the baseline held 7–15% in stocks while the ranker held 73–92%.

Applying the two fixes to the same checkpoints, without retraining (baseline's holdings, CE minus baseline):

| Variant | Split | γ=3 | γ=9 | γ=18 | γ=35 |
|---|---|---|---|---|---|
| As trained | Validation | −36.7 | −68.6 | −102.4 | −140.0 |
| 10% cap enforced | Validation | −2.9 | −4.6 | −17.8 | −27.1 |
| Cap + baseline's cash share | Validation | −4.3 | −3.2 | −6.7 | −6.3 |
| As trained | Train | +12.7 | +13.7 | +12.2 | +8.7 |
| Cap + baseline's cash share | Train | +4.7 | +5.6 | +5.9 | +5.8 |
| Cap + baseline's cash share | Dev | +2.1 | +0.4 | −0.2 | 0.0 |

More than half of the apparent training gain came from breaking the cap. A rerun of the milestone settings with
curve logging (`ranker_v0curves_sigma_gru_news`) showed that dev only turned positive at epochs 6–8, the same
epochs where the largest position crossed 10%: the milestone's early stopping selected on cap-breaking.

## 3. Instrumentation added

- **Learning curves.** Every ranker and forecaster run writes a per-epoch CSV and PNG to
  `data/processed/results/curves/` (`src/curves.py`). The ranker figure shows loss, CE minus baseline per split
  and per investor, return / risk-penalty / cost parts, largest position against the cap, and share in stocks.
- **Error analysis.** Each ranker run writes `<name>_splits.csv` (CE minus baseline on train, train-dev, dev and
  validation; baseline's and own holdings) and `<name>_worst_weeks.csv`.
- **Backtest.** `common.backtest` now cuts any weight above the cap and records the largest weight asked for,
  the variance penalty and the sum of daily losses. Existing validation rows are unchanged.
- **Reproducibility.** `ranker.py --milestone` reproduces the milestone ranker bit for bit (identical weights);
  the GRU+news forecasters rerun under a `_curves` tag reproduce the milestone metrics exactly.
- **Forecaster curves** (`forecaster_*_gru_news_curves_s0`): the risk model's dev loss is best after the first
  epoch; the return model's loss sits at about 1.0 on train, dev and validation alike, so it is not overfitting
  and there is almost no signal to fit.

## 4. Ranker v1: constraints built in

`ranker_v1_sigma_gru_news`: hard cap inside the network, correction to each log weight bounded at ±1, cash share
taken from the baseline, early stopping on dev with the untrained model as a candidate.

CE minus baseline by epoch (baseline's holdings, mean of investors and seeds):

| Epoch | Train | Train-dev | Dev | Validation |
|---|---|---|---|---|
| 2 | +0.9 | +1.7 | −0.9 | +1.4 |
| 5 | +2.1 | +0.7 | −0.6 | +0.9 |
| 8 | +3.6 | −1.3 | −1.0 | −2.2 |

All three seeds kept epoch 0, so v1 **is** the baseline; on its own holdings it is within 0.04 pp/yr of the
baseline on dev and validation. It never breaks the cap.

## 5. Capacity and regularization ablation

`src/ranker_ablation.py` → `ranker_ablation.csv`, `curves/ranker_ablation.png`. Stock-mix ranker, 3 seeds, fixed
30 epochs, baseline's holdings, CE minus baseline in pp/yr.

| Variant | Parameters | Train, epoch 30 | Train-dev, epoch 30 | Validation, epoch 30 | Best train-dev (epoch) | Dev there | Validation there |
|---|---|---|---|---|---|---|---|
| Linear | 13 | +0.81 | +1.86 | +1.79 | +1.94 (20) | −0.86 | +1.79 |
| MLP, 2 layers of 2 | 35 | +0.73 | +1.41 | +1.07 | +1.64 (12) | −0.71 | +1.26 |
| MLP, 2 layers of 4 | 77 | +1.78 | +0.84 | +0.96 | +2.33 (11) | −0.77 | +1.71 |
| MLP, 2 layers of 8 | 185 | +3.03 | −1.18 | −1.00 | +2.02 (6) | −0.90 | +1.69 |
| MLP, 2 layers of 16 | 497 | +4.27 | −1.57 | −3.99 | +1.91 (5) | −1.10 | +1.75 |
| MLP, 2 layers of 32 | 1,505 | +6.48 | −1.96 | −6.30 | +1.71 (3) | −0.82 | +1.24 |
| MLP, 2 layers of 64 (v1) | 5,057 | +9.89 | −2.99 | −7.53 | +1.73 (2) | −0.88 | +1.43 |
| Residual MLP, 4 blocks of 64 | 34,817 | +13.47 | −2.96 | −6.38 | +1.85 (5) | −3.24 | −0.64 |
| 2 × 64, weight decay 0.01 | 5,057 | +2.71 | −1.26 | −1.10 | +1.71 (4) | −0.74 | +1.33 |
| 2 × 64, weight decay 0.1 | 5,057 | 0.00 | −0.01 | −0.01 | +0.27 (1) | −0.10 | +0.13 |
| 2 × 64, bound 0.3 | 5,057 | +3.60 | +0.05 | −1.85 | +1.04 (6) | −0.45 | +0.56 |
| 2 × 64, bound 3 | 5,057 | +15.58 | −6.32 | −8.61 | +2.09 (2) | −1.22 | +1.83 |

- The linear and 2–4 unit networks hold their held-out gain for all 30 epochs; from 8 units up the peak comes
  earlier and the fall afterwards is deeper.
- The peak is about +1.5 to +2 pp/yr at every capacity, so the part that carries over is linear in the inputs.
- The residual (ResNet-style) network is the worst on held-out data. Dev is negative for every variant.

## 6. Linear ranker on its own holdings

`ranker_linear_sigma_gru_news`: 13 parameters, early stopping on train-dev (kept epochs 16–23), so dev is
untouched.

| Weeks | γ=3 | γ=9 | γ=18 | γ=35 |
|---|---|---|---|---|
| Dev (51) | +5.9 [−3.9, +19.1] | +3.4 [−4.5, +12.2] | +0.2 [−6.4, +5.4] | −1.2 [−5.0, +1.8] |
| Validation (76) | −4.2 [−14.4, +6.2] | +3.0 [−4.3, +10.8] | +1.6 [−3.3, +6.2] | −0.1 [−4.9, +4.7] |
| Pooled (127) | −0.1 [−7.9, +8.1] | +3.2 [−2.4, +9.2] | +1.0 [−2.8, +4.7] | −0.5 [−3.8, +2.7] |

A tie. Its weights agree across seeds: toward 12-to-2-month momentum (+0.12 to +0.15) and the last week's return
(+0.05 to +0.07); away from volatility (−0.09, −0.12), the largest daily return (−0.06), beta (−0.05) and dollar
volume (−0.08). The positive weight on the 5-day return is unexplained: that feature is negatively related to
next week's return.

## 7. The Table 1 features: where they go and what they predict *(interactive)*

| Table 1 block | Forecasters | Ranker | Ridge baseline |
|---|---|---|---|
| Daily, 60-day window: return, return − SPY, SPY return, log(high/low), volume vs. 60-day average | Yes | No | No |
| Daily news: FinBERT sentiment, number of articles, has-news flag | Yes ("+ news") | No | No |
| Weekly: volatility, beta, returns over 5/20/60 days and months 12–2, largest daily return, dollar volume | No | Yes | Yes |
| Market, for cash: SPY volatility and return, average stock volatility | No | Milestone ranker only | No |

No raw price or volume level reaches any model; the open price is not used. Rank correlation of each feature with
next week's return and volatility, across the 500 stocks (train / dev / validation):

| Feature | Return | Volatility |
|---|---|---|
| Absolute daily return, last 5 days | −0.011 / −0.001 / −0.002 | 0.45 / 0.36 / 0.43 |
| log(high/low), last 5 days | −0.010 / −0.002 / 0.001 | 0.56 / 0.47 / 0.53 |
| Volume vs. 60-day average | −0.010 / −0.001 / −0.011 | −0.03 / −0.02 / 0.00 |
| FinBERT sentiment, last 5 days | −0.001 / 0.003 / 0.007 | −0.04 / −0.06 / −0.09 |
| Number of articles | −0.007 / 0.001 / −0.005 | −0.01 / −0.03 / −0.02 |
| Has-news flag | −0.004 / −0.003 / −0.006 | −0.02 / −0.05 / −0.04 |
| Volatility, 20 days | −0.009 / −0.007 / −0.004 | 0.54 / 0.42 / 0.51 |
| Volatility, 60 days | −0.008 / −0.015 / −0.006 | 0.58 / 0.47 / 0.54 |
| Beta | −0.002 / −0.011 / −0.009 | 0.41 / 0.32 / 0.43 |
| Return, 5 days | −0.015 / −0.027 / −0.014 | −0.05 / −0.07 / −0.07 |
| Return, 20 days | −0.015 / −0.013 / −0.024 | −0.08 / −0.10 / −0.11 |
| Return, 60 days | 0.002 / −0.006 / −0.014 | −0.08 / −0.07 / −0.17 |
| Return, months 12 to 2 | 0.017 / 0.022 / 0.018 | 0.00 / 0.11 / −0.19 |
| Largest daily return | −0.009 / −0.015 / −0.002 | 0.43 / 0.33 / 0.38 |
| Dollar volume | −0.005 / 0.007 / 0.007 | −0.08 / −0.06 / −0.08 |

Forecasts on disk that the ranker does not take as input, same measure against the return: GRU+news return
forecast 0.021 / 0.026 / 0.020; ridge return forecast 0.024 / 0.018 / 0.013; GRU+news risk forecast about 0.
The market features do predict next week's market volatility (rank correlation across weeks 0.4–0.6).

The forecasters cannot work out two of the weekly features from 60 days of returns: momentum over months 12 to 2
and the size of the stock (they see volume only relative to its own average).

## 8. Forecaster inputs: raw price window or calculated features

`src/build_candles.py`, `src/forecaster_inputs.py` → `forecaster_inputs.csv`,
`curves/forecaster_inputs_{vol,alpha}.png`. Raw = 60 days of log open, high, low, close relative to the window's
last close, dollar volume as a level, the SPY path, and the same news columns. Mean ± spread over 3 seeds.

| Encoder | Inputs | Risk, validation: volatility rank correlation | Risk, validation: NLL | Risk, dev: volatility rank correlation | Return, validation: rank correlation | Return, dev |
|---|---|---|---|---|---|---|
| GRU | Calculated | 0.580 ± 0.006 | −2.380 ± 0.021 | 0.516 | 0.017 ± 0.005 | 0.021 |
| GRU | Raw | 0.570 ± 0.003 | −2.360 ± 0.026 | 0.503 | 0.015 ± 0.006 | 0.014 |
| GRU | Both | 0.586 ± 0.005 | −2.343 ± 0.011 | 0.527 | 0.013 ± 0.005 | 0.022 |
| CNN | Calculated | 0.574 ± 0.006 | −2.414 ± 0.017 | 0.517 | 0.013 ± 0.010 | 0.028 |
| CNN | Raw | 0.570 ± 0.004 | −2.366 ± 0.024 | 0.510 | 0.009 ± 0.007 | 0.017 |
| CNN | Both | 0.577 ± 0.003 | −2.361 ± 0.043 | 0.521 | 0.005 ± 0.003 | 0.019 |

Raw alone is slightly worse on every measure. Both together rank volatility marginally better but have a worse
validation NLL. Return forecasts do not improve. The calculated features stay.

## 9. Rankers against textbook Markowitz, and the two steps to the main baseline

Validation, own holdings.

| Comparison | γ=3 | γ=9 | γ=18 | γ=35 |
|---|---|---|---|---|
| Linear ranker vs. textbook Markowitz | −6.1 [−50, +53] | +23.3 [−22, +90] | +50.9 [+4, +138] | +62.0 [+8, +163] |
| Ranker v1 vs. textbook Markowitz | −1.9 [−43, +56] | +20.3 [−24, +85] | +49.3 [+3, +137] | +62.1 [+8, +164] |
| Milestone ranker vs. textbook Markowitz | −49.2 [−112, +24] | −36.3 [−104, +35] | −26.3 [−94, +39] | −40.6 [−132, +39] |
| Step 1: equal expected returns vs. textbook | −8.7 [−50, +49] | +12.9 [−24, +65] | +34.5 [+2, +88] | +57.2 [+10, +143] |
| Step 2: forecast volatilities vs. step 1 | +6.8 [−2, +17] | +7.3 [−10, +31] | +14.8 [−5, +49] | +4.9 [−6, +23] |
| Main baseline vs. cash | +11.1 [−49, +51] | −7.0 [−60, +25] | −9.2 [−48, +16] | −12.0 [−43, +7] |
| Main baseline vs. SPY + cash | +11.7 [−10, +31] | +2.2 [−16, +18] | −4.7 [−24, +10] | −9.6 [−30, +3] |

Textbook Markowitz uses each stock's own 252-day average return; it holds 12–22 stocks and trades 15–22% a week.
The main baseline gives every stock the same expected return and uses the GRU+news volatilities; it holds 44–51
stocks and trades 4–5% a week. The rankers' margin over textbook Markowitz is inherited from the baseline.

## 10. Where the CE is: the share in stocks *(interactive)*

CE (%/yr) of the main baseline when its share in stocks is multiplied by k (baseline's holdings; k = 1 is the
baseline; at most fully invested):

| Split | γ | k=0 | 0.25 | 0.5 | 0.75 | 1 | 1.5 |
|---|---|---|---|---|---|---|---|
| Train | 3 | 0.3 | 3.4 | 6.4 | 9.1 | 11.7 | 11.7 |
| Train | 9 | 0.3 | 3.1 | 5.3 | 7.0 | 8.1 | 8.2 |
| Train | 18 | 0.3 | 2.5 | 3.8 | 4.2 | 3.6 | 3.2 |
| Train | 35 | 0.3 | 1.5 | 1.9 | 1.5 | 0.4 | −2.9 |
| Dev | 3 | 1.9 | 0.2 | −1.8 | −4.1 | −6.8 | −6.8 |
| Dev | 9 | 1.9 | 0.0 | −2.8 | −6.3 | −10.7 | −10.6 |
| Dev | 18 | 1.9 | −0.1 | −3.5 | −8.2 | −14.3 | −15.9 |
| Dev | 35 | 1.9 | 0.5 | −2.3 | −6.6 | −12.4 | −18.6 |
| Validation | 3 | 1.7 | 6.0 | 9.3 | 11.6 | 12.9 | 14.0 |
| Validation | 9 | 1.7 | 2.2 | 1.2 | −1.2 | −5.2 | −11.2 |
| Validation | 18 | 1.7 | 1.7 | 0.1 | −2.9 | −7.4 | −14.5 |
| Validation | 35 | 1.7 | 0.6 | −1.7 | −5.3 | −10.2 | −16.7 |

- The baseline's share in stocks averages 100 / 91 / 80 / 50% on validation for γ = 3 / 9 / 18 / 35. The γ=35
  investor was 93% in stocks on 2020-02-21.
- The two worst validation weeks (decided 2020-02-21 and 2020-03-06) move the baseline's CE from 34.9 to 12.8
  (γ=3), 15.9 to −5.2 (γ=9), 9.4 to −7.5 (γ=18) and 3.8 to −10.2 (γ=35).
- A multiplier chosen per investor on all 416 training weeks (0.70 for γ=18, 0.50 for γ=35) gave +7.1
  [+0.2, +14.6] and +10.0 [+0.1, +24.1] on dev and +5.3 [−3.6, +19.9] and +8.5 [−2.4, +27.6] on validation. The
  training gain that picked them was only +0.6 and +1.5 pp/yr. For γ=9 training picked 1.20, which cost 3.8 on
  validation.

## 11. Goal-conditioned exposure rule

`ranker.py --cash goal`: the baseline's share in stocks is multiplied by `k(γ) = exp(a − b (g − g_min))` with
`b ≥ 0` (g = standardized log γ), cut to [0.05, 1.5], portfolio at most fully invested. Two learned numbers; a
more cautious investor never gets a larger multiplier; untrained, k = 1 and the ranker is the baseline.

### Stabilizing the fit

The first runs gave the two numbers a constant 10× learning rate and they jittered. Agustin diagnosed the
learning rate, not mini-batching, and the test confirmed it. Exposure-only ranker, standard investors:

| Fit | Epochs | k(9) / k(18) / k(35), seed 0 | k(35), seed 1 | Epoch-to-epoch jitter of k(35) | Train gain, pp/yr |
|---|---|---|---|---|---|
| 10× constant (first runs) | 30 | 1.10 / 0.95 / 0.83 | 0.86 | 6–8% | 0.07 |
| 1× constant | 30 | 1.01 / 0.97 / 0.94 | 0.94 | 0.7% | 0.03 |
| 1× constant | 150 | 1.03 / 0.95 / 0.87 | 0.87 | 0.8% | 0.06 |
| 10×, cosine decay to zero | 60 | 1.09 / 0.95 / 0.83 | 0.85 | 0.2% | 0.07 |
| 10×, cosine decay to zero | 150 | 1.20 / 0.99 / 0.82 | 0.82 | none | 0.086 |
| Exact solve (bounded L-BFGS on all weeks) | – | 1.23 / 0.98 / 0.80 | same | none | 0.088 |

Recipe used from here on: mini-batches, `--expo_lr 10 --lr_decay cosine --epochs 150 --select last` (no early
stopping). It lands on the exact optimum (`--expo_fit exact`); for loss-averse investors the two agree to two
decimals. Seeds agree to 0.01.

### Multipliers and how well the training weeks pin them down

Block bootstrap over the 374 fitted weeks, 200 refits (`<name>_exposure.csv`):

| Ranker | γ=9 | γ=18 | γ=35 |
|---|---|---|---|
| Standard, exposure only | 1.20 [0.99, 1.50] | 0.99 [0.57, 1.19] | 0.82 [0.34, 1.00] |
| Standard, exposure + linear mix | 1.06 [0.90, 1.50] | 0.93 [0.65, 1.34] | 0.83 [0.48, 1.00] |
| Loss-averse, exposure only | 1.02 [0.45, 1.50] | 0.72 [0.20, 1.00] | 0.52 [0.09, 0.92] |
| Loss-averse, exposure + linear mix | 0.94 [0.60, 1.46] | 0.81 [0.34, 1.12] | 0.70 [0.20, 0.88] |

The intervals are wide because the training objective is almost flat in these numbers: the whole rule is worth
0.09 pp/yr on train for standard investors and 0.5 for loss-averse ones.

### Backtest on own holdings, standard investors

| Ranker | Weeks | γ=3 | γ=9 | γ=18 | γ=35 |
|---|---|---|---|---|---|
| Exposure only (`ranker_expo_sigma_gru_news`) | Dev | 0.0 | −0.1 | +1.0 [−1.5, +2.9] | +6.2 [+0.2, +12.8] |
| | Validation | −1.0 [−4.0, +2.6] | −2.2 [−15.5, +5.6] | −0.7 [−2.9, +1.7] | +6.5 [−2.0, +20.6] |
| | Pooled (127) | −0.6 [−2.4, +1.4] | −1.4 [−9.3, +3.5] | 0.0 [−1.6, +1.6] | +6.3 [+0.5, +15.6] |
| Exposure + linear mix (`ranker_linexpo_sigma_gru_news`) | Dev | +1.1 [−5.1, +8.4] | +2.9 [−3.8, +10.1] | +2.7 [−4.3, +9.1] | +5.7 [0.0, +12.1] |
| | Validation | −1.0 [−8.2, +5.8] | +2.6 [−2.9, +7.9] | +2.1 [−2.6, +7.7] | +5.8 [−1.2, +16.3] |
| | Pooled (127) | −0.2 [−5.1, +4.9] | +2.7 [−1.6, +7.0] | +2.3 [−1.4, +6.7] | +5.7 [+1.1, +13.0] |

Neither dev nor validation is used in training or selection, so they can be pooled. For γ=35 the ranker beats
the baseline with an interval that excludes zero. The first, noisy run had also shown +5.4 on dev for γ=18; the
stable fit leaves that investor's share essentially unchanged and the gain is gone. The exposure-only rule
raises γ=9's share by a fifth, which costs 1.4 pp/yr (not significant).

Learning curves of the best standard ranker (exposure + linear mix; loss = minus CE, %/yr, baseline's holdings):

| Split | Baseline (epoch 0) | Ranker (epoch 150) | Improvement |
|---|---|---|---|
| Train | −5.93 | −7.03 | 1.09 |
| Train-dev | −5.94 | −7.98 | 2.03 |
| Dev | 11.03 | 10.07 | 0.95 |
| Validation | 2.50 | 0.18 | 2.31 |

## 12. Loss-averse investors

`--kappa 0.1`: the score is `U − 0.1 × (sum of the week's daily losses)`, in training and in every CE. The
baseline ignores it, so it is no longer the optimal rule. With 0.2 (the value in `src/portfolio_ranker`) the train-optimal
answer is to hold almost no stocks, so 0.1 was used. Under this score the baseline's CE is −14.5 / −17.9 / −21.0
/ −17.0 on dev and 4.2 / −12.4 / −13.0 / −13.8 on validation.

| Ranker | Weeks | γ=3 | γ=9 | γ=18 | γ=35 |
|---|---|---|---|---|---|
| Exposure only (`ranker_expo_la_sigma_gru_news`) | Dev | 0.0 | −0.1 | +11.6 [+2.8, +20.2] | +13.2 [+1.8, +27.9] |
| | Validation | −1.1 [−4.1, +2.3] | −0.1 [−1.6, +0.8] | +7.0 [−5.8, +26.6] | +12.7 [−2.2, +37.6] |
| | Pooled (127) | −0.7 [−2.5, +1.3] | −0.1 [−1.0, +0.4] | +8.8 [−0.1, +21.0] | +12.9 [+2.5, +29.3] |
| Exposure + linear mix (`ranker_linexpo_la_sigma_gru_news`) | Dev | +3.1 [−4.5, +13.5] | +1.4 [−3.6, +7.3] | +8.8 [+1.1, +16.3] | +10.5 [+2.1, +21.2] |
| | Validation | −1.8 [−9.2, +5.8] | +3.1 [−3.2, +10.5] | +6.1 [−2.9, +19.4] | +10.7 [−0.6, +29.4] |
| | Pooled (127) | +0.2 [−5.4, +6.5] | +2.5 [−1.8, +7.5] | +7.2 [+0.7, +16.1] | +10.6 [+2.9, +22.9] |

Validation alone is not significant for any investor; the pooled results lean on dev.

## 13. The baseline underestimates portfolio risk *(interactive)*; decision: leave it

Realized variance divided by the variance the optimiser expected, for the main baseline's portfolios:

| Period | γ=3 | γ=9 | γ=18 | γ=35 | Single stocks |
|---|---|---|---|---|---|
| Train | 0.97 | 1.05 | 1.47 | 1.68 | 0.99 |
| Dev | 1.72 | 1.97 | 2.30 | 2.88 | 1.09 |
| Validation | 3.75 | 3.43 | 2.76 | 3.39 | 1.51 |

Single-stock risk is forecast well; portfolio risk is not. The optimiser chooses among 500 stocks with
correlations estimated from 252 days and favours combinations whose risk looks low by chance; the correlation
shrinkage weight is only 5–10%. A cautious investor's share in stocks scales with one over the variance, so this
is close to what the exposure rule corrects.

**Decision (Agustin, 2026-11-28):** the baseline is not to be fixed; the ranker should beat it as it is. The
report should say that the ranker corrects this underestimate.

## 14. Lead not yet built: the baseline's recent risk miss *(interactive)*

The ratio of realized to forecast variance of the baseline's portfolio over the last 13 weeks (past weeks only)
predicts next week's ratio: rank correlation across weeks 0.22 / 0.20 / 0.25 / 0.28 on train, 0.43 / 0.32 / 0.28
/ 0.20 on dev and 0.37 / 0.33 / 0.32 / 0.28 on validation for γ = 3 / 9 / 18 / 35.

Scaling the share in stocks by that ratio to the power −0.5, with nothing fitted (baseline's holdings):

| Period | γ=3 | γ=9 | γ=18 | γ=35 |
|---|---|---|---|---|
| Train | −0.6 [−1.3, 0.0] | −0.3 [−1.0, +0.4] | +1.3 [0.0, +2.7] | +1.6 [+0.2, +3.5] |
| Dev | +1.6 [−5.2, +7.9] | +4.0 [−2.8, +10.5] | +7.5 [−0.1, +15.5] | +8.7 [+0.9, +19.1] |
| Validation | −2.8 [−26.8, +27.8] | +7.3 [−8.5, +33.6] | +5.3 [−3.8, +20.9] | +6.9 [−1.4, +21.5] |

Unlike the investor-only rule it shows up on train (1.3–1.6 against 0.09 pp/yr) and it helps γ=9 on dev and
validation. Proposed as a third input to the exposure rule; not built.

## 15. Checks *(interactive)*

### The 10% cap is not binding

On validation the baseline has a stock at the cap in 16% / 18% / 0% / 0% of weeks, holding 2% / 2% / 0% / 0% of
the portfolio. The cap trims 0.7% / 0.4% / 0.1% / 0.0% of the linear ranker's portfolio. Raising the cap would
change almost nothing, and it would mean re-running every baseline.

### When the market changes

SPY 20-day volatility, annualised; training median 11%. Stretches above 25%:

| Period | Split | Weeks | Peak | Fall from the high |
|---|---|---|---|---|
| May–Jun 2010 | Train | 6 | 33% | −13% |
| Aug–Dec 2011 | Train | 19 | 48% | −19% |
| Aug–Sep 2015 | Train | 4 | 32% | −12% |
| Feb 2018 | Dev | 3 | 28% | −10% |
| Dec 2018–Jan 2019 | End of dev, start of validation | 4 | 31% | −19% |
| Mar–May 2020 | Validation | 11 | 93% | −34% |
| May–Jul 2022 | Test | 10 | 34% | −23% |
| Oct–Dec 2022 | Test | 9 | 30% | −25% |

The largest break is the week after the 2020-02-21 decision: volatility went from about 14% to 93% in five
weeks. Nothing signalled it on 21 February.

### With and without 2020

| Period | Weeks | Weeks above 25% volatility | SPY return per year |
|---|---|---|---|
| Train 2010–2017 | 416 | 7% | +14% |
| Dev 2018 | 51 | 6% | −2% |
| Validation, with 2020 | 76 | 20% | +12% |
| Validation, 2019 only | 52 | 6% | +25% |
| Test 2021–2023 | 151 | 13% | +11% |
| Of which 2022 | 52 | 38% | −16% |

Exposure + linear mix against the main baseline on validation, own holdings:

| Weeks | γ=3 | γ=9 | γ=18 | γ=35 |
|---|---|---|---|---|
| All 76 | −1.0 [−8.2, +5.8] | +2.6 [−2.9, +7.9] | +2.1 [−2.6, +7.7] | +5.8 [−1.2, +16.3] |
| 2019 only (52) | −0.4 [−6.8, +6.2] | −0.1 [−5.5, +5.8] | −0.9 [−5.4, +3.3] | −0.1 [−4.2, +3.2] |
| 2020 only (24) | −2.5 [−21.0, +14.0] | +8.5 [−3.7, +20.4] | +8.4 [−0.4, +20.8] | +18.5 [+1.3, +50.1] |

The ranker's validation gain is all in 2020; on 2019 alone every ranker ties the baseline. Excluding 2020 would
remove the ranker's result and leave a validation set calmer than the test set, which contains 2022. The main
baseline against textbook Markowitz on 2019 alone is still +33.4 [+2.3, +78.4], +31.7 [+5.6, +69.9] and +32.1
[+8.2, +69.5] for γ = 9, 18, 35.

## 16. Reading the results

- **Statistical power.** Week to week the ranker differs from the baseline by roughly ±0.6% of wealth; a real
  gain of 2 pp/yr is about 0.04% a week. On 76 weeks the interval is about ±7 pp/yr (linear ranker, γ=9); it
  narrows with the square root of the weeks: about ±6 at 127, ±4 at 285, ±2 at about 1,000.
- **Bias and variance.** The 64-unit and residual networks had high variance (train +9.9 / +13.5, train-dev
  −3.0). The current rankers (15 parameters) have low variance: train-dev improves at least as much as train and
  seeds agree. What dominates is data mismatch between periods: the baseline's own loss is −5.9 on train, +11.0
  on dev and +2.5 on validation, against the 1–2 points a ranker moves. The remaining bias is not fixed by
  capacity; it needs inputs that carry more information.
- **Negative losses are normal here.** The ranker's loss is minus a return, and the forecaster's is a
  log-likelihood of a quantity with a small scale; neither has a floor at zero.

## 17. Caveats

- The exposure rule was designed after seeing that less stock helped on dev and validation. Training and
  selection used train only, but the clean check is the 2021–2023 test set.
- The exposure gains come from the sell-offs of late 2018 and early 2020. In a rising market the rule gives up a
  little return.
- Significance holds on the pooled 127 weeks and on dev, not on validation alone.
- Validation has been looked at many times.
- Rankers are trained with the baseline's holdings and backtested on their own; the two scorings differ by a few
  pp for the exposure rule.
- Prices are survivors only (see the README).

## 18. Not done

- Exposure rule that reacts to the baseline's recent risk miss (section 14).
- Investors not seen in training (γ = 5, 26).
- Several validation windows across 2015–2020; reporting calm and turbulent weeks separately.
- Training history that includes a deeper crash (before 2010); training on the ranker's own holdings.
- Weekly features as extra inputs to the forecasters; averaging the encoders' risk forecasts.
- The single test run on 2021–2023.

## 19. Code and files

New: `src/curves.py`, `src/ranker_ablation.py`, `src/build_candles.py`, `src/forecaster_inputs.py`.
Changed: `src/ranker.py` (rewritten; options `--cap`, `--bound`, `--cash base|goal|learned`, `--arch
none|linear|mlp|resmlp`, `--width`, `--depth`, `--wd`, `--select dev|train_dev|last`, `--kappa`, `--expo_fit`,
`--expo_lr`, `--lr_decay`, `--boot`, `--milestone`), `src/forecaster.py` (curves, `--inputs calc|raw|both`,
`--tag`), `src/common.py` (cap in the backtest, extra columns), `src/report.py`, `src/analysis_deltas.py`,
`src/forecast_train_weeks.py`, `run_all.sh` (step 8), `README.md`, `pyproject.toml` and `uv.lock` (matplotlib).

Results in `data/processed/results/`:

| File | Contents |
|---|---|
| `runs.jsonl` | Every run with its configuration and split dates (62 new lines) |
| `val_table.csv`, `val_delta.csv` | Validation CE of every strategy, with the new rankers added |
| `ranker_ablation.csv` | Section 5 |
| `forecaster_inputs.csv` | Section 8 |
| `<ranker>_splits.csv`, `_worst_weeks.csv`, `_val_summary.csv`, `_exposure.csv` | Per-ranker error analysis, sections 4, 6, 11, 12 |
| `<ranker>_closed_loop.parquet` | Weekly backtest rows on dev and validation, ranker and baseline (not in git) |
| `curves/*.png`, `curves/*.csv` | Learning curves of every run (not in git) |

Figures worth opening first: `curves/ranker_ablation.png`, `curves/ranker_v0curves_sigma_gru_news.png`,
`curves/ranker_linexpo_sigma_gru_news.png`, `curves/ranker_expo_la_sigma_gru_news.png`,
`curves/forecaster_inputs_vol.png`.

To reproduce the scripted results after the milestone pipeline has run: step 8 of `run_all.sh`.
