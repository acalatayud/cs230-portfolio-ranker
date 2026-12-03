# Experiments: stage 1 and stage 2

Every experiment run on `cs230-dv` (37 stocks) and on the main repo's 500-stock panel, with its result and
where the numbers come from. Companion to the main repo's `EXPERIMENTS.md` (Agustin's experiments on the
500-stock pipeline, the baseline). §0-§17 are stage 1; §18 is stage 2. The 2021–2023 test set was used once
(§18.10).

## How to read the numbers

- **Investor score and CE.** Weekly `U = Σ_d R_d − γ/2 Σ_d R_d² − κ Σ_d max(−R_d, 0) − cost × turnover`;
  CE = 52 × mean(U), in % per year. Cost 10 bp, at most 10% in one stock, cash earns the fed funds rate.
- **Investors.** The baseline's γ = 3, 9, 18, 35; γ = 9 without tobacco and oil ("ESG"); γ = 5 and 26, never seen
  in training (marked \*); a loss-averse γ = 9 investor (κ = 0.2 in run 01, 0.1 afterwards, as in the main repo).
- **Splits.** History 2005–2009 (risk model and ranker only, from run 02), train 2010–2017 (a random 10% held out
  as train-dev), dev 2018, validation 2019-01 to 2020-06 (77 weeks), test 2021–2023 (not used in stage 1).
- **Main baseline.** Markowitz with equal expected returns, HAR risk forecasts and the trading-cost term.
- **Differences** are CE minus the main baseline in %/yr with 95% intervals from a paired 4-week block bootstrap
  (2,000 resamples); `*` = interval excludes zero. Rankers are averages of 3 seeds.
- **Files.** `experiments/<run>/` holds each run's tables (`ce_by_goal.csv`, `deltas.csv`, `per_goal.csv`, ...) and
  its `run.json` (configuration, data and code fingerprints). Runs 01–04 used earlier code states; the code now
  reproduces run 05 (`experiments/base_model/params.json`; see §17 and `experiments/README.md`).

> **Status: read §18 first.** A review of the code and the literature found problems that affect the
> numbers in §0-§13: holiday-week double counting (17% of weeks), published baselines forced fully invested,
> walk-forward folds using later years' statistics, a weak 500-stock baseline, and news/earnings never reaching the
> ranker. The numbers below are kept as the earlier protocol's. The corrected protocol and v2 are in §18.
>
> **Where v2 stands** (final development runs, 3 seeds, 2015-01 to 2020-06, 286 weeks; §18.9):
> - **Consistency:** 0% violations for ours, 94-98% for every Markowitz and DeepPPP version.
> - **Average CE:** our policy's structure without training scores +1.9 %/yr on 500 stocks and +2.9 on 1000, the
>   highest of all strategies. Against the strongest fair baseline (Markowitz + deep risk) the difference is
>   +1.2 [-1.3, +4.1] and +2.6 [-0.5, +6.6]: not significant on average, ahead in 6 of 6 years on 1000 stocks.
> - **Training the policy does not help:** the trained ranker scores +1.3 and +1.8.
> - **Who gains:** cautious investors (gamma = 35 on 1000 stocks: +5.9 [+2.3, +9.8], Holm p = 0.03). Aggressive
>   investors (gamma = 3, 5) do slightly better with Markowitz.
> - **Deep risk forecaster** (GRU on prices, FinBERT news, earnings): beats HAR in 9 of 9 years.
> - **Deep return forecaster:** rank IC +0.020; it does not pay after costs, with or without the skill gate.
> - **The earlier headline gains** (+16 / +24 %/yr on 500 / 1000 stocks, +79 over DeepPPP) do not survive the
>   corrected protocol and fair baselines.
>
> **Test years** (2021-01 to 2023-12, 154 weeks, run once after pre-registration; §18.10):
> - **Consistency:** 0% violations for ours, 85-100% for the others.
> - **Pre-registered primary** (untrained structure minus Markowitz + deep risk): +1.1 [-0.8, +3.1] on 500
>   stocks, -0.7 [-3.9, +3.2] on 1000. Not significant.
> - **Trained ranker** (secondary): +2.8 [+0.4, +5.4] and +3.3 [-0.1, +7.4] over the same baseline, and ahead
>   of the untrained structure, the reverse of development.
> - **Nothing beat cash:** cash +2.2, ours -4.5, Markowitz + deep risk -7.2 and -7.7, DeepPPP + cash -2.3 and -1.1.

## 0. Headline: our approach, what it achieves, and what is not yet shown

**Claim we can support:** the certified ranker gives guaranteed goal consistency and loss-limit control at no
significant cost in risk-adjusted return. It matches a strong Markowitz baseline and beats the published learned
portfolio methods for cautious investors. **Not yet shown:** that it beats a risk-aware Markowitz baseline. No
difference against Markowitz is statistically significant, and on 500/1000 stocks the Markowitz baseline had
no risk forecast (see 0.4). The pre-registered v2 test (rolling origin, Markowitz + deep risk, 2021–2023 run
once) decides this; its result is in §18.10.

### 0.1 What is new (our USP)

One network recommends a portfolio for many investors with different goals (risk aversion, loss aversion,
exclusions, weekly loss limits), and **two properties are guaranteed on the portfolios actually held, every week,
on any market path**:

1. **Goal consistency.** A more cautious investor never holds more of any stock, nor more predicted risk, than a
   bolder one. On 37 stocks Markowitz breaks this in 15% of investor-weeks and DeepPPP in 12%.
2. **Loss limits.** An investor who says "I don't want to lose more than L in a week more than α of the time"
   gets a breach rate of at most α + (log(1/L) + η)/(ηT), whatever the returns.

How the design delivers both, and why it is new:

| Component | What it does | Prior work | What is new here |
|---|---|---|---|
| Shared stock mix × monotone exposure | Investors with the same exclusions hold `x_i · p`; the exposure `x_i` is a network output that can only fall as γ or κ rises | Preference-conditioned portfolio networks (FiLM-conditioned RL, hypernetworks over risk aversion, 2026) measure monotonicity after training, at best | Consistency **guaranteed by construction**, including after trading and price moves (proof sketch in the README) |
| Order-preserving loss-limit controller | Adaptive-conformal caps on exposure, taken in order of caution | Conformal decision theory (2023) controls one decision-maker; nested online conformal (2026) orders prediction intervals, not decisions | Per-investor breach guarantee **coupled across investors** so the ordering survives |
| Cost-aware Markowitz mix + no-trade bands | Starts from the cost-aware Markowitz portfolio; trades only beyond learned bands | No-transaction band networks (2021), one investor at a time | Bands shared by a family so they keep the ordering; turnover at Markowitz's level |
| Training | Differentiable simulation of 13 weeks on its own holdings, all investors at once, maximizing the investor score; walk-forward selection over 2014–2018 | Deep hedging (2019), parametric portfolio policies | Applied to a goal-conditioned, guaranteed policy |

A literature search (README) found no portfolio policy with guaranteed consistency on executed
portfolios and no online risk control coupled across several investors. The tests check both guarantees on
random networks and on adversarial return sequences (`tests/test_certified.py`).

### 0.2 Results against the baseline (validation 2019-01 to 2020-06; no difference vs Markowitz is significant)

**Main result: 500 stocks** (the main repo's FNSPID panel, top 500 by dollar volume each week; validation Jan 2019 to
Jun 2020; CE in %/yr; ours minus each with 95% paired block-bootstrap intervals; §11–12):

| Strategy | γ=3 | γ=9 | γ=18 | γ=35 | Average |
|---|---|---|---|---|---|
| Markowitz, equal returns, Ledoit-Wolf risk (no risk forecast) | 6.3 | −12.6 | −22.4 | −15.2 | −10.9 |
| DeepPPP (Simon et al. 2025) | 5.0 | −12.8 | −34.0 | −76.6 | −29.6 |
| **Certified ranker (ours)** | **15.1** | **4.8** | **1.1** | **0.3** | **+5.3** |
| Ours − Markowitz | +8.8 [−17, 49] | +17.4 [−10, 67] | +23.5 [−6, 78] | +15.4 [−3, 49] | **+16.3** [−7, 60] |
| Ours − DeepPPP | +10.1 [−14, 51] | +17.6 [−17, 81] | +35.1 [−13, 132] | +76.8 [−5, 234] | **+34.9** [−10, 123] |

**Same direction at every universe size** (average CE over the four investors; §13). These are the same 76
weeks and the same baseline without a risk forecast, so they are not independent confirmations:

| Universe | Markowitz | DeepPPP | **Ours** | Ours − Markowitz |
|---|---|---|---|---|
| 100 stocks | −6.9 | −26.5 | **+0.9** | +7.9 |
| 500 stocks | −10.9 | −29.6 | **+5.3** | +16.3 |
| 1000 stocks | −15.0 | −36.4 | **+9.0** | +24.1 |

**37 stocks** (8 investors, incl. unseen and loss-averse; §10, §12): within noise of the stronger Markowitz baseline
with HAR risk forecasts for all eight investors (average −2.1 vs −0.6 %/yr, difference −1.5 [−5, 3]), and well ahead
of both papers: +30.5 [−7, 94] %/yr on average over DeepPPP and +41.2 [−8, 120] over the LSTM portfolio of Zhang et al., significant
for the most cautious investor against both (+79 [6, 205] and +110 [6, 285]).

**Beyond returns:**

| 37 stocks / 100–1000 stocks | Ours | Markowitz | DeepPPP |
|---|---|---|---|
| Consistency violations (investor-weeks) | **0% / 0%** | 15.3% / 0–1.7% | 12.2% / 1.9–6.4% |
| Weekly loss-limit breaches, 37 stocks (target ≤ 5%) | **1.3%** | 1.8% | 4.7% |
| Weekly turnover | 4% / 1–7% | 3% / 1–6% | 28% / 15–41% |
| Maximum drawdown, 37 stocks | **14%** | 15% | 27% |

### 0.3 Improvement over our own starting point (same weeks, so this comparison is fair)

| Version | 500 stocks: average CE | 500 stocks: turnover | 37 stocks: average CE | 37 stocks: turnover |
|---|---|---|---|---|
| Baseline ranker (`ranker_v0`, rerun) | −49.6 | 58–82% | – | – |
| Ranker v1, consistency by penalty | – | – | −9.0 | 7% |
| Certified ranker, cost-free stock mix | −0.3 | 3–8% | −4.8 | 16% |
| **Final certified ranker** (cost-aware mix) | **+5.3** | **2–7%** | **−2.1** | **4%** |

The last step is significant on its own: final minus the cost-free version on the same 37-stock weeks,
+2.7 [+0.1, +6.1] %/yr averaged over the eight investors (significant for 6 of 8 individually).

### 0.4 Threats to validity

| # | Threat | Effect on the results above | Addressed by |
|---|---|---|---|
| 1 | **No significant difference vs Markowitz.** Every interval on 500/1000 stocks includes zero; on 37 stocks the gap to the main baseline is −1.5 [−5, 3] | "Better than Markowitz" is a point estimate, not a finding | More weeks: v2 rolling origin (~285 development weeks) + the test |
| 2 | **Weak baseline on the panel.** The 500/1000-stock Markowitz uses Ledoit-Wolf risk with no risk forecast; ours has a risk correction (risk-miss rule). Where Markowitz had HAR risk forecasts (37 stocks), ours tied or slightly lost. Never compared with the main repo's GRU-based main baseline (§11) | Much of the panel lead may come from having a risk correction at all | v2 primary opponent: Markowitz + deep risk |
| 3 | **Learning adds little.** The untrained structure scored −1.0 vs −2.1 trained (37 stocks); walk-forward chose 1 epoch; larger networks overfit | The gains come mostly from the designed structure (cost-aware mix, exposure rule, risk-miss rule, controller), not from training | v2 reports the untrained ablation against the trained model |
| 4 | **One window dominated by a crash.** 76–77 weeks including March 2020; cautious investors gained mostly by holding less stock through it | Likely to lag fully invested strategies in a steady bull market | v2: 2015–2020 by year, then 2021–2023 |
| 5 | **Validation reused for decisions.** Five versions compared on the same weeks; the turnover problem was diagnosed on validation; 1000 stocks promoted after scoring best there | Validation numbers are optimistic (selection bias) | Pre-registration (`PREREGISTERED.md`) and a test run once |
| 6 | **Comparison with the papers is partly unfair by design.** DeepPPP and DLPO cannot hold cash, so they must lose on CE for cautious investors. In raw profit DeepPPP earned more for cautious investors on 500 stocks | The margins over the papers overstate the method's advantage | v2 adds DeepPPP + cash |
| 7 | **Panel protocol.** The 500/1000-stock runs used early stopping on 2018, not walk-forward, and only the four baseline investors | Less honest selection than the 37-stock runs | v2: strict walk-forward folds, 7 investors |
| 8 | **Survivorship.** Prices include only surviving companies; the 37 stocks were chosen today as large firms listed since 2005 | Flatters every strategy, most of all buy-and-hold and fully invested ones | Stated; a point-in-time universe would need delisted prices |
| 9 | **Costs.** A flat 10 bp is optimistic for less liquid names in the 1000-stock universe | Flatters the 1000-stock results | v2 cost check with 25 bp on illiquid stocks |
| 10 | **Cash beats everyone** for the most cautious investors in this window (1.7 %/yr) | "Best strategy" for them is cash | Stated |

What is **not** threatened: the guarantees (C1, C2) are proven and tested on random networks and adversarial
returns; the turnover reduction and the improvement over our own earlier versions are measured on identical
weeks (+2.7 [+0.1, +6.1] over the cost-free version).

## 1. Summary

| # | Question | Answer |
|---|---|---|
| 2 | Does cs230-dv reproduce the baseline setting? | Yes: cash 1.7%/yr; SPY + cash invests 100/58/29/15% (main repo code: 100/59/30/15) |
| 3 | Are next-week returns predictable? | No: validation rank IC −0.001 to 0.003 for Ridge, GBT, LSTM, ensemble |
| 3 | Is risk predictable? | Yes: HAR volatility rank IC 0.48 vs 0.43 for trailing volatility, QLIKE 0.62 vs 0.79 |
| 3 | Bias, variance or mismatch? | Return models overfit noise; the risk model generalizes; rankers suffer mismatch between periods |
| 4 | Does a goal-conditioned network with a consistency *penalty* work? | No: significantly worse than the baseline for 4 of 8 investors; 2.3% inconsistent weeks |
| 5–6 | Can consistency and loss limits be *guaranteed*? | Yes, by construction (certified ranker): 0% inconsistent weeks vs 15–17.5% for Markowitz |
| 6 | vs published deep-learning portfolios | Far better for cautious investors (γ=35: −11 vs −83 and −110 %/yr) |
| 7 | Why did the baseline ranker fail? | Unenforced 10% cap (up to 89% in one stock, 74% of weeks for γ=3); see also the main repo's §2 |
| 8 | More history, risk-miss input, linear mix? | Better on dev, not on validation |
| 9 | Choose on 2018, or walk-forward over 2014–2018? | Walk-forward: better for 6 of 8 investors; it chooses almost no learning (1 epoch) |
| 10 | Where does the turnover come from? | 90% from the shared stock mix changing week to week |
| 10 | Cost-aware stock mix (37 stocks) | Turnover 16% → 4%; CE −5.5 → −2.1 avg; no investor significantly behind Markowitz any more |
| 11 | On 500 stocks | Highest CE for all 4 investors: ahead of Markowitz (+9 to +23) and DeepPPP (+10 to +77); not significant |
| 12 | Directly against the published papers (37 stocks) | Ahead in all 16 investor comparisons; significant for γ=35 against both, borderline for γ=26 |
| 13 | 100, 500 or 1000 stocks? | Ours highest for every investor at every size; advantage over Markowitz grows: +8, +16, +24 %/yr (not significant) |

### Final decisions of stage 1

| Decision | Choice | Why | Evidence |
|---|---|---|---|
| Method | **Certified ranker**: shared stock mix from the cost-aware Markowitz portfolio (γ = 9, own holdings path) plus a linear tilt; exposure monotone in γ and κ with the fixed risk-miss rule; no-trade bands; order-preserving loss-limit controller | Guarantees consistency and loss limits on executed portfolios; trades like Markowitz | §5, §10 |
| Training and selection | 13-week rollouts on its own holdings; candidate and epochs chosen walk-forward over 2014–2018 (chose: risk-miss rule, 1 epoch); final fit on 2005–2018; 3 seeds averaged | Choosing on 2018 alone misled; walk-forward was better for 6 of 8 investors | §8, §9 |
| Main reported setting | **500-stock FNSPID panel** (top 500 by dollar volume each week, no hindsight), the four baseline investors | Chosen in advance, as in the baseline; liquid stocks make 10 bp costs realistic | §11 |
| Robustness | 100 and 1000 stocks (size study); the 37-stock universe as the testbed for ablations, extra investors and paired tests against the papers | Shows the result is not tied to one universe | §12, §13 |
| Comparisons reported | Markowitz with the same inputs (main baseline), cash, SPY + cash; published DeepPPP (Simon et al. 2025) and LSTM portfolio (Zhang et al. 2020) | The claim is against the baseline and the papers; the baseline's ranker is background only | §12 |
| Metrics | CE per investor; ours minus each strategy with a paired 4-week block bootstrap; consistency violations, loss-limit breaches, turnover | One optimizing metric, three satisficing ones | §6, §12 |
| Investors | γ = 3, 9, 18, 35; γ = 9 without tobacco and oil; unseen γ = 5, 26; loss-averse γ = 9 with κ = 0.1 (as in the main repo) | κ = 0.2 made holding almost no stock optimal | §6 |
| Headline claim | "Highest CE for every investor at 100, 500 and 1000 stocks; within noise of Markowitz on 37 stocks; ahead of both published methods everywhere; the only method with guaranteed consistency and loss limits; most gaps not significant over 77 weeks" | Every part is backed by a table and an interval | §11–13 |
| Final check | The 2021–2023 test set, once, in both pipelines, after freezing code, settings and the list of reported rows | Validation has been looked at many times | §15 |

Rejected or not pursued, and why:

| Alternative | Why not |
|---|---|
| Consistency by penalty (ranker v1) | No guarantee (2.3% violations) and significantly worse than the baseline for 4 of 8 investors (§4) |
| Return forecasts as expected returns | Validation rank IC about 0 (§3); the final ranker uses equal expected returns |
| Larger networks, attention stock mix | Better on training and dev, not on validation; walk-forward prefers almost no learning (§8, §9) |
| A scalar trade gate (partial rebalancing) | Collapsed to cash in training and did not cut turnover; replaced by no-trade bands (dev-year runs, not saved) |
| Cost-free Markowitz as the starting mix | Caused about 90% of the turnover (§10) |
| Early stopping on 2018 alone | Replaced by walk-forward (§9) |
| 37 stocks as the main universe | Hand-picked large companies known today: hindsight bias |
| 1000 stocks as the main universe | Would be chosen after seeing it score best; adds less liquid stocks whose costs exceed 10 bp |
| Qlib benchmarks, FNSPID `dataset_test` | They score return forecasts and next-day single-stock prices, not portfolios for investors |
| An earlier course report on LSTM price prediction (Fall 2020) | Price-level RMSE without a persistence baseline; related work only |
| PPO baseline, chart-image CNN, pretrained sequence encoder | Not built (§16) |

Known gap: the 500-stock runs still choose epochs by early stopping on 2018, not walk-forward (§16).

## 2. Setting and reproduction

`cs230-dv` was aligned with the baseline protocol (investors, score, splits, cap, cash rate, block bootstrap).
Checks: cash earns 1.7%/yr as in the baseline; the SPY + cash equity share `min(1, ratio/γ)` is
100 / 58 / 29 / 15% for γ = 3 / 9 / 18 / 35 (main repo `src/common.py`: 100 / 59 / 30 / 15; the baseline text says
100 / 70 / 35 / 18, which disagrees with both). Training on 2005 instead of 2010 halves the SPY ratio (2008 is
included), so the baselines keep 2010–2017.

## 3. Forecasters and diagnostics (`experiments/01_certified_first/`)

Rank IC on validation; train / random train-dev / dev / validation for the diagnosis (`diagnostics.csv`).

| Model | Train | Train-dev | Dev | Validation |
|---|---|---|---|---|
| HAR risk model (volatility IC) | 0.483 | 0.468 | 0.392 | 0.483 |
| Ridge (return IC) | 0.031 | −0.013 | 0.015 | 0.001 |
| Gradient-boosted trees | 0.067 | −0.008 | −0.010 | −0.001 |
| LSTM, 3 seeds | 0.020 | −0.025 | 0.018 | 0.003 |
| Ensemble | 0.029 | −0.018 | 0.023 | 0.003 |

- **Variance:** the return models fall from train to train-dev (same years), so they fit noise. HAR does not.
- **Mismatch:** HAR drops on 2018 and recovers on validation: a regime effect, not overfitting.
- Fitting HAR on 2005–2017 (run 02 on) moves validation QLIKE from 0.63 to 0.62; IC is unchanged.

## 4. Ranker v1: one goal-conditioned network, consistency by penalty (`ranker/train.py`)

FiLM-conditioned stock encoder with attention across stocks, capped softmax, learned no-trade band, consistency
penalty on predicted variance, trained on 13-week rollouts of its own holdings. Run 01, validation:

| Ranker | γ=3 | γ=9 | γ=18 | γ=35 | ESG | γ=5\* | γ=26\* | Loss-averse |
|---|---|---|---|---|---|---|---|---|
| v1 | −6.8 | −11.0 | −14.5 | −2.7 | −8.4 | −8.6 | −10.2 | −22.5 |
| v1 trained on base holdings (baseline-style) | −7.1 | −11.1 | −21.6 | −20.9 | −7.4 | −7.7 | −28.7 | −26.4 |
| Main baseline | −0.7 | 1.6 | −2.9 | −2.3 | 3.4 | 1.3 | −3.8 | −8.8 |

v1 is significantly worse than the baseline for γ = 9, 18, ESG and loss-averse. The baseline-style variant is
significantly worse for γ = 35, 26 and loss-averse, so training on the ranker's own holdings matters for this
design. Dev improved (loss 0.146 → 0.035–0.057) by cutting exposure in 2018, which did not carry over.

## 5. Certified ranker: design (`model/certified.py`, `model/controller.py`, README)

Investors with the same exclusions hold `w_i = x_i · p`: one learned stock mix `p` scaled by an exposure `x_i` that is
non-increasing in risk and loss aversion by construction. No-trade bands with a family-wide width and an
order-preserving adaptive-conformal controller keep two guarantees on the executed portfolios, for any return path:
**(C1)** a more cautious investor never holds more of any stock, nor more predicted variance, than a less cautious
one; **(C2)** each investor's weekly loss-limit breach rate is at most `α + (log(1/L) + η)/(ηT)`. Tests check both on
random networks and on adversarial return sequences (`tests/test_certified.py`).

## 6. Certified ranker against everything (run 01, `experiments/01_certified_first/`)

| Strategy | γ=3 | γ=9 | γ=18 | γ=35 | ESG | γ=5\* | γ=26\* | Loss-averse (κ=0.2) |
|---|---|---|---|---|---|---|---|---|
| Main baseline | −0.7 | 1.6 | −2.9 | −2.3 | 3.4 | 1.3 | −3.8 | −8.8 |
| Certified ranker | 1.1 | −3.9 | −10.1 | −11.3 | −2.1 | −0.1 | −10.9 | −15.1 |
| DeepPPP (Simon et al. 2025) | −5.9 | −22.1 | −44.1 | −82.7 | −19.9 | −11.3 | −67.0 | −40.7 |
| LSTM portfolio (Zhang et al. 2020) | 2.1 | −18.9 | −50.3 | −109.6 | −18.9 | −4.9 | −78.2 | −40.1 |

| | Inconsistent investor-weeks | Loss-limit breaches (target ≤ 5%) | Turnover / week |
|---|---|---|---|
| Certified ranker | 0.0% | 1–3% | 16% |
| Main baseline | 17.5% | 1–3% | 2.8% |
| DeepPPP | 1.9% | 4–10% | 22% |

The published methods are fully invested by design, which is what sinks them for cautious investors. Removing the
loss-limit controller cost 5–8 %/yr of CE in this run.

## 7. The main repo's ranker, rerun (`experiments/panel_500/`, `scripts/main_panel/run_main_ranker_cpu.py`)

Main repo pipeline rebuilt from raw data (FNSPID prices, EDGAR, FRED); equal-returns plug-in Markowitz reproduced
within 0.2 pp of the baseline (6.3 / −12.6 / −22.4 / −15.2 vs 6.1 / −12.5 / −22.2 / −15.1). `ranker_v0` rerun on CPU:
−8.5 / −40.2 / −65.6 / −84.3 (baseline −12.5 / −37.2 / −50.0 / −50.0), turnover 58–82% a week.
`scripts/main_panel/audit_main_ranker_cap.py`: the 10% cap was a training penalty only; at evaluation ranker_v0 held more than
10% in one stock in 74% (γ=3) and 34% (γ=35) of weeks, up to 89% and 53%. Fixed in the main repo since (commit
3976820).

## 8. More history, risk-miss input, linear mix (run 02, `experiments/02_history_riskmiss_linear/`)

Changes: ranker and HAR trained on 2005–2017 (2008 included); exposure input = log(realized / predicted variance)
of the Markowitz mix over weeks t−13 to t−2; exposure adjustment bounded to e^±1.5; linear stock mix. Dev loss
(lower is better, 3 seeds): untrained 0.105, trained on 2010–2017 only 0.088, no risk-miss input 0.068, all changes
0.055, attention mix 0.050 (previous version about 0.083). Validation did not follow: −0.0 / −5.0 / −10.7 / −10.2,
about the same as run 01, and the untrained structure was the best certified variant.

## 9. Walk-forward selection (run 03, `experiments/03_walkforward/`)

For each candidate (learned; learned + fixed risk-miss rule `exposure × (realized/predicted)^−0.5`) and each year
2014–2018: train on the years before, score 0–12 epochs on that year from cash; choose the lowest mean loss; train
once on 2005–2018. Training helped in 2014, 2016 and 2018 and hurt in 2017; the choice was the rule with 1 epoch.

| Certified ranker | Average CE over 8 investors (%/yr) |
|---|---|
| Chosen on 2018 only (run 02 protocol) | −6.6 |
| Walk-forward choice | −5.5 (better for 6 of 8 investors) |
| Untrained | −4.5 |
| Main baseline | −0.6 |

## 10. Turnover and the cost-aware stock mix (run 04, `experiments/04_cost_aware_mix/`)

`scripts/turnover_breakdown.py` (untrained ranker, cost-free mix, validation): weekly turnover 26 / 24 / 22 / 13% for
γ = 3 / 9 / 18 / 35, of which 24 / 22 / 18 / 11 points from the shared stock mix changing and 2 / 2 / 6 / 5 from
exposure. Fix: the shared mix is taken from the cost-aware Markowitz portfolio (γ = 9, run along its own holdings),
which trades only when the gain beats the cost. Walk-forward again chose the risk-miss rule with 1 epoch
(`ranker_selection.csv`: mean loss −0.0279 against −0.0262 untrained).

| Strategy | γ=3 | γ=9 | γ=18 | γ=35 | ESG | γ=5\* | γ=26\* | Loss-averse | Avg |
|---|---|---|---|---|---|---|---|---|---|
| Main baseline | −0.2 | 1.8 | −2.7 | −2.1 | 3.5 | 1.7 | −3.5 | −3.3 | −0.6 |
| **Certified ranker** | **0.2** | **−0.2** | **−4.6** | **−4.0** | **1.6** | **0.5** | **−5.9** | **−4.6** | **−2.1** |
| Certified, cost-free mix | −2.8 | −3.7 | −7.4 | −4.6 | −2.2 | −2.7 | −7.1 | −8.1 | −4.8 |
| Certified, untrained | 1.5 | 0.6 | −3.9 | −2.3 | 2.4 | 0.9 | −3.7 | −3.8 | −1.0 |
| DeepPPP | −5.9 | −18.0 | −39.7 | −83.2 | −18.0 | −9.9 | −60.4 | −26.1 | −32.7 |

Certified minus main baseline: +0.5 [−7, 12], −2.0 [−7, 3], −1.8 [−4, 1], −1.9 [−5, 0], −1.9 [−7, 3], −1.2 [−7, 6],
−2.4 [−6, 0], −1.3 [−7, 6]: none significant (run 03: 6 of 8 significant). Turnover 4.1% (main baseline 2.8%);
inconsistent weeks 0% (15.3%); breaches 1.3% (1.8%); maximum drawdown 14% (15%). The untrained structure is again
slightly better than the walk-forward choice on validation; the risk-miss rule hurt γ = 35 (−2.3 → −5.8).

## 11. On the 500-stock panel (`scripts/main_panel/run_on_main_panel.py`, `experiments/panel_500/`)

Same data, backtest, base and bootstrap as the main repo; universe changes weekly (the shared mix is carried to
the next week's stocks; leavers are sold). Four baseline investors; early stopping on 2018 (not walk-forward).

| Strategy | γ=3 | γ=9 | γ=18 | γ=35 |
|---|---|---|---|---|
| Cash | 1.7 | 1.7 | 1.7 | 1.7 |
| Equal-returns plug-in Markowitz | 6.3 | −12.6 | −22.4 | −15.2 |
| ranker_v0 (rerun) | −8.5 | −40.2 | −65.6 | −84.3 |
| Certified, cost-free mix | 2.8 | −0.4 | −2.8 | −0.9 |
| **Certified, cost-aware mix** | **15.1** | **4.8** | **1.1** | **0.3** |

Cost-aware certified minus Markowitz: +8.8 [−17, 49], +17.4 [−10, 67], +23.5 [−6, 78], +15.4 [−3, 49]. Cost-free
certified minus ranker_v0: +11 [−27, 73], +40 [−7, 134], +63 [0.5, 187]\*, +83 [4, 234]\*. Turnover 2–7% a week;
share in stocks 90 / 67 / 31 / 15%; no consistency violations. Not compared in a paired test with the main repo's
GRU-based main baseline or its newer rankers (needs the GPU forecasts).

## 12. Ours against the baseline and the published papers, paired tests

Ours minus each strategy, paired 4-week block bootstrap on the same weeks (`experiments/05_vs_papers/vs_ours.csv`,
`experiments/panel_500/panel_vs_ours.csv`). `*` = interval excludes zero.

**37 stocks** (same run as section 10; CE of the papers in section 10):

| Ours minus | γ=3 | γ=9 | γ=18 | γ=35 | ESG | γ=5\* | γ=26\* | Loss-averse |
|---|---|---|---|---|---|---|---|---|
| Markowitz + HAR (baseline) | +0.5 [−7, 12] | −2.0 [−7, 3] | −1.8 [−4, 1] | −1.9 [−5, 0] | −1.9 [−7, 3] | −1.2 [−7, 6] | −2.4 [−6, 0] | −1.3 [−7, 6] |
| DeepPPP (Simon et al. 2025) | +6.2 [−23, 39] | +17.8 [−12, 64] | +35.1 [−6, 107] | +79.2 [6, 205]\* | +19.6 [−13, 69] | +10.4 [−16, 44] | +54.5 [−0, 151] | +21.5 [−10, 71] |
| LSTM portfolio (Zhang et al. 2020) | +2.9 [−24, 32] | +23.4 [−14, 78] | +50.5 [−7, 143] | +110.4 [6, 285]\* | +25.2 [−14, 80] | +10.1 [−20, 47] | +77.0 [−1, 208] | +30.0 [−12, 93] |

**500 stocks** (DeepPPP trained per investor on the panel, same weeks and early stopping; Zhang et al.'s LSTM
needs a fixed asset list and the universe changes weekly, so it is not run there):

| Strategy | γ=3 | γ=9 | γ=18 | γ=35 | Turnover / week | Inconsistent weeks |
|---|---|---|---|---|---|---|
| Markowitz, equal expected returns | 6.3 | −12.6 | −22.4 | −15.2 | 2–5% | 0% |
| DeepPPP | 5.0 | −12.8 | −34.0 | −76.6 | 22–37% | 6.4% |
| **Certified ranker (ours)** | **15.1** | **4.8** | **1.1** | **0.3** | **2–7%** | **0%** |

| Ours minus | γ=3 | γ=9 | γ=18 | γ=35 |
|---|---|---|---|---|
| Markowitz | +8.8 [−17, 49] | +17.4 [−10, 67] | +23.5 [−6, 78] | +15.4 [−3, 49] |
| DeepPPP | +10.1 [−14, 51] | +17.6 [−17, 81] | +35.1 [−13, 132] | +76.8 [−5, 234] |

Ours is ahead of both papers in every comparison (16 of 16 on 37 stocks, 4 of 4 on 500 stocks); with 76–77 weeks
that include March 2020, only the most cautious investor's gap is significant (37 stocks). Cash still beats every
strategy for the most cautious investors in this window (1.7 %/yr).

## 13. Universe size: 100, 500 and 1000 stocks (`experiments/size_study/`)

The top N common stocks by median 60-day dollar volume each week, as in the main repo (`build_panel.py`): 100 = the
first 100 of the 500-stock universe; 1000 = the panel rebuilt with N = 1000 (`scripts/main_panel/build_panel_n.py`, 1,802
different stocks). Same code, weeks, backtest and bootstrap at every size. Average CE over the four investors:

| Universe | Markowitz (equal returns) | DeepPPP | **Certified (ours)** | Ours − Markowitz | Ours − DeepPPP |
|---|---|---|---|---|---|
| 100 | −6.9 | −26.5 | **+0.9** | +7.9 [−4, +29] | +27.4 [−10, +99] |
| 500 | −10.9 | −29.6 | **+5.3** | +16.3 [−7, +60] | +34.9 [−10, +123] |
| 1000 | −15.0 | −36.4 | **+9.0** | +24.1 [−9, +86] | +45.4 [−10, +151] |

Per investor at 1000 stocks (γ = 3 / 9 / 18 / 35): ours 21.1 / 9.7 / 3.8 / 1.6, Markowitz 6.2 / −8.9 / −26.5 / −30.8,
DeepPPP −2.5 / −16.5 / −40.1 / −86.3. Ours is highest for every investor at every size (12 of 12 against each), trades
2–7% a week like Markowitz (DeepPPP 15–41%), and has no consistency violations (Markowitz 1.7% at 1000 stocks,
DeepPPP 1.9–6.4%). Markowitz gets worse as the universe grows, consistent with its growing underestimate of
portfolio risk (main repo `EXPERIMENTS.md` §13). The 500-stock universe stays the main result (chosen before these
runs, as in the baseline); 1000 adds less liquid stocks whose real costs exceed 10 bp.

## 14. Reading the results

- **Bias and variance.** Larger rankers (attention, FiLM) improve training and dev, and lose on validation; the
  walk-forward selection prefers almost no learning. With about 700 weekly decisions and returns near noise, the
  policy is in the high-variance regime; capacity belongs where data is plentiful (per-stock forecasters).
- **Data mismatch** between periods dominates: what helps in 2018 does not help in 2017 or 2019–2020.
- **What worked was structure:** guaranteed consistency, exact caps, the cost-aware mix, more stocks.

## 15. Caveats

- Validation has been looked at many times; the test set is the clean check.
- Much of the gain for cautious investors comes from holding less stock through the March 2020 crash.
- 76–77 validation weeks: intervals of ±5–60 %/yr.
- The 500-stock runs use early stopping on 2018, not walk-forward, and only the four baseline investors.
- Prices are survivors only.

## 16. Not done

Walk-forward on the 500-stock panel; extra investors on the panel; retraining during evaluation (expanding
window); return/risk forecasts and pretrained sequence
encoders as ranker inputs; a capacity sweep; a PPO baseline; a chart-image CNN; the 2021–2023 test run. Stage 2
(§18) did the first three, the forecasts as ranker inputs, and the test run.

## 17. Reproducing

The layout is described in the README: an experiment is a directory with a `params.json`;
`experiments/base_model/params.json` is the final configuration (identical to run 05's).

```bash
# cs230-dv (37 stocks, runs 04/05): from cs230-dv/, about 25-30 minutes on CPU
.venv/bin/python train.py --model_dir experiments/base_model
.venv/bin/python evaluate.py --model_dir experiments/base_model --split val    # tables in experiments/base_model/val/
# 500-stock panel: from the main repo root, after its pipeline has built data/processed/panel/panel.npz
PYTHONPATH=src:cs230-dv/src .venv/bin/python cs230-dv/scripts/main_panel/run_on_main_panel.py OUT_DIR --seeds 3
# other universe sizes: --top-n 100, or build a 1000-stock panel and pass it
PYTHONPATH=src .venv/bin/python cs230-dv/scripts/main_panel/build_panel_n.py 1000 data/processed/panel/panel_1000.npz
PYTHONPATH=src:cs230-dv/src .venv/bin/python cs230-dv/scripts/main_panel/run_on_main_panel.py OUT_DIR \
    --panel data/processed/panel/panel_1000.npz
```

The restructuring into this layout (package `cs230_baselines` → `portfolio_ranker`) changed no
number: train → save → load → evaluate reproduces the previous code's tables bit for bit on synthetic data
(`tests/test_golden.py`) and on a short real-data run. Earlier runs' `run.json` files record the old
`python -m cs230_baselines ...` commands.

## 18. Stage 2: review, corrected protocol and v2

### 18.1 Is the idea new? (literature search)

| Idea | Closest prior work | Verdict |
|---|---|---|
| FinBERT news sentiment + LSTM/GRU forecasts -> portfolio | FinBERT-LSTM (arXiv 2211.07392); Jiang & Zeng 2023 (2306.02136); many FNSPID follow-ups | Not new |
| + earnings reports / filings | Earnings-day multimodal LSTM/Transformer with FinBERT (2605.25894); 10-K/10-Q text in deep RL portfolios (2412.17293); LLM newsflow portfolios (Guo & Hauptmann, EMNLP 2024 industry; 2407.18103) | Not new |
| One network for many investors' goals | DeepPPP (Simon et al., Management Science 2026): risk aversion as a regularizer; preference-conditioned PPO with FiLM (2609.02677); quantile-targeted policies (2510.19271) | Exists; consistency across investors is measured after the fact, never guaranteed |
| Conformal control of trading losses | Regime-weighted conformal risk control for portfolio VaR (2602.03903); temporal conformal prediction (2507.05470) | Exists for one portfolio; not coupled across investors |
| Learned covariance / decision-focused risk | DFL covariance for the minimum-variance portfolio (2508.10776); end-to-end covariance cleaning (2507.01918) | Exists for one investor |

The original plan (forecast prices from news, earnings and the goal, then optimize) is not new on its own. What
remains new is **C1 + C2 on executed portfolios** (§5): no work found guarantees that a more cautious investor never
holds more, or couples loss-limit control across investors to keep that order. v2 therefore keeps the certified
policy as the contribution and makes the deep learning do what it can do on this data: forecast risk (and, weakly,
returns) from prices, news and earnings, pooled over 500-1000 stocks.

### 18.2 What the review found in the earlier results

1. **The learned part added nothing measurable.** The policy has 626 parameters, walk-forward picks 1 epoch, and
   on 37 stocks the untrained structure beats the trained ranker (average CE -1.0 vs -2.1 %/yr, run 05), which
   trails Markowitz + HAR (-0.6). The 500/1000-stock gains come from the structure (cost-aware mix, Merton-scaled
   exposure that is cut in turbulent markets), not from training.
2. **Weak 500-stock baseline.** §11-§13 compare with Ledoit-Wolf Markowitz. The main repo's stronger GRU-news risk
   baseline (`plugin_gru_news_risk`, average about -2.5 %/yr on the same weeks) was never paired-tested.
3. **Published baselines were handicapped.** DeepPPP and DLPO were fully invested by construction, which explains
   most of the "+79 %/yr vs DeepPPP" for gamma = 35; DLPO ignored exclusions; their training charged turnover
   against last week's target weights instead of drifted holdings.
4. **Holiday weeks.** Holding was a fixed 5 trading days, but 126 of the 728 panel weeks (17%) are followed by a
   4-day week (one by a 3-day week). The day after the next decision was counted in two weeks, and its price move
   leaked into the next decision's holdings. This affected every strategy in both pipelines (main repo
   `src/common.py:46-49`, unchanged since it is the main repo's code).
5. **Walk-forward look-ahead.** Folds 2014-2017 used the 2010-2018 mean return (which drives the base QP), HAR
   fits and cross-fitting that included later years.
6. **In-sample "dev" loss.** The final certified model trains on 2005-2018 and was "scored" on 2018.
7. **Panel decisions used next week's cash rate**, and the panel runs early-stopped on 2018 rather than walk-forward.
8. **The original signals never reached the ranker.** `use_news` was off everywhere, the ranker's inputs were
   fixed to price features, and EDGAR was used only to classify tickers.
9. **77 validation weeks, examined many times**, with March 2020 dominating the cautious investors' results.

### 18.3 Fixes in the 37-stock pipeline

| Fix | Where | Effect on the golden synthetic run |
|---|---|---|
| Hold until the next decision date (4 days in holiday weeks) | `data/features.py:holding_days`, `evaluation/backtest.py`, `data/weeks.py`, SPY ratio | none (no holidays in the synthetic calendar); `tests/test_backtest.py` |
| DeepPPP + cash, DLPO + cash (per investor, utility, exclusions); turnover on drifted holdings | `model/published.py`, `training/published.py`, `strategies/published.py` | new rows; DeepPPP/DLPO as published move slightly |
| Strict walk-forward: each fold rebuilt from earlier years (mean return, HAR, cross-fitting; boundary week purged) | `training/weeks.py:strict_fold`, `WalkForwardParams.strict` | certified rows change |
| Fit-on-2018 losses reported as `fit_loss_2018_in_sample/...` | `training/ranker.py`, `cli/train.py` | new column `dev_in_sample` |

All baselines and forecaster tables of the golden run are unchanged (`tests/golden/SOURCE_COMMIT`).

### 18.4 v2 on the panel (`src/portfolio_ranker/panel/`)

Self-contained (reads the main repo's `panel.npz`, does not import its code); commands in the README.

| Part | What | Why |
|---|---|---|
| Earnings (`panel/earnings.py`) | 8-K item 2.02 dates from `submissions.zip` (after 16:00 New York -> next day); SUE from XBRL EPS as first reported (Q4 = annual - Q1..Q3), usable after the filing | Post-earnings drift and the volatility around announcements are among the best documented weekly effects; point in time by construction |
| News (`panel/features.py`) | FinBERT 5-day sentiment, sentiment surprise, abnormal news volume; market-wide sentiment and volume | News volume predicts volatility; sentiment is the original idea |
| Deep forecasters (`panel/forecast.py`) | GRU over 60 days of prices, volume and news + static features (about 40k parameters); risk (QLIKE on realized variance) and return (listwise IC loss); refit every year, 3 seeds | Capacity where data is plentiful (350k-700k stock-weeks). Every forecast is out of sample, including the policy's training weeks |
| Certified ranker v2 (`panel/policy.py`) | Same network and guarantees; new inputs only in the shared-mix tilt (deep return forecast, news, earnings) and the family-wide exposure head (market news, earnings season); deep risk in Sigma; risk-miss signal on the panel; loss-averse families in training | C1/C2 hold for any inputs (§5) |
| Baselines (`panel/baselines.py`) | Cost-aware Markowitz with Ledoit-Wolf / HAR / deep risk, and **+ deep returns** (mu_i = mu + IC_prev sigma_i z_i), SPY + cash, cash; DeepPPP as published and + cash on the same features | The comparison that matters is against Markowitz with the same forecasts |
| Backtest (`panel/backtest.py`) | Holding until the next decision; cash rate known at the decision; leavers sold; kappa in U; optional 25 bp cost beyond the 500 most traded stocks | Fixes 18.2 (4), (7) |

Overfitting controls: the policy stays low-capacity (760 parameters, of which 19 in the linear tilt over 18 stock
features); forecasters are small (about 40k parameters), early-stopped on the previous year, 3-seed ensembles; market features are standardized with earlier
years only; walk-forward can choose 0 epochs; no setting is tuned on 2019-2020.

### 18.5 Protocol

- **Development:** rolling origin over 2015-01 to 2020-06 (286 weeks instead of 77). Each January: walk-forward on
  the 3 previous years, train on everything before, decide the year's weeks; holdings and controllers continue
  across years. Per-year CE shows whether a result is only March 2020.
- **Test:** 2021-01 to 2023-12, once, after `experiments/PREREGISTERED.md` is committed (done: §18.10).
- **Primary comparison:** certified v2 minus Markowitz + deep risk, average CE over 7 investors; Holm-adjusted
  per-investor tests. First planned against Markowitz + deep risk + deep returns; switched after the
  development previews showed that version is the weaker one (§18.6), which makes the test harder for us.
  After the final development runs (§18.9) the primary method became the untrained structure, with the
  trained ranker secondary; `experiments/PREREGISTERED.md` is the binding version.
- **Leakage tests** (`tests/test_panel.py`): shocking every return, news item and earnings event after a cutoff
  changes no feature on or before it (checked to fail when a one-day leak is injected); year statistics and
  market standardization use earlier years only.

### 18.6 Results

**Forecasters (preview: 1 seed, price + news + earnings, `preview_news_earn_scores.csv`).** The deep risk model
has the lowest QLIKE in all 9 years 2012-2020 and a volatility rank IC of 0.57-0.65, against 0.52-0.60 for HAR
and 0.47-0.57 for trailing volatility. The return rank IC is small: +0.012 on average, positive in 7 of 9 years,
best in 2015 (+0.049, t = 2.8), negative in 2016-2017.

**Development previews (1 seed; `experiments/v2_preview_500/`, `v2_preview_1000/`).** CE in %/yr over 2015-01 to
2020-06 (286 weeks), averaged over the 7 investors; brackets are 95% block-bootstrap intervals for ours minus that
row.

| Strategy | 500 stocks | ours minus it | 1000 stocks | ours minus it |
|---|---|---|---|---|
| All cash | +1.1 | +0.2 [-7.5, +6.7] | +1.1 | +0.5 [-6.7, +6.5] |
| SPY + cash | +0.3 | +1.0 [-4.9, +6.4] | +0.3 | +1.3 [-4.4, +7.2] |
| Markowitz, Ledoit-Wolf | -1.8 | +3.0 [-3.2, +12.2] | -2.2 | +3.8 [-5.1, +18.5] |
| Markowitz + HAR risk | -0.3 | +1.6 [-1.7, +5.7] | -0.5 | +2.0 [-2.8, +9.4] |
| Markowitz + deep risk | +0.7 | +0.5 [-2.1, +3.6] | +0.0 | +1.5 [-2.4, +6.7] |
| Markowitz + deep risk + deep returns | -1.8 | +3.0 [-1.1, +8.0] | -5.8 | +7.4 [+1.5, +14.6] |
| **Certified ranker v2 (ours)** | **+1.2** | | **+1.6** | |
| DeepPPP, as published | -14.7 | +15.9 [-1.0, +40.3] | -15.6 | +17.2 [-0.9, +44.7] |
| DeepPPP + cash | -6.6 | +7.9 [-2.4, +21.1] | -5.2 | +6.7 [-2.6, +18.8] |

Consistency violations (stock): 0.0% for ours, 80-98% for every other strategy.

What the previews show:
- Ours has the best average CE in both universes, but against the best baseline (Markowitz + deep risk) the
  difference is small and not significant. Against the baseline first planned as primary (+ deep returns) it is
  significant on 1000 stocks, because that baseline is weak: the return forecast raises its weekly turnover from
  about 2% to 28% for gamma = 3.
- The deep risk forecaster helps every Markowitz version: average CE goes from LW to HAR to deep risk.
- Ours is the defensive strategy. It loses less in 2015, 2018 and 2020 (1000 stocks, 2020: -12.5 vs -22.7 %/yr)
  and trails in 2017. Its gain grows with caution: on 1000 stocks it is behind for gamma = 3 and 5 and ahead for
  gamma >= 9, most for gamma = 35 (+6.0 [+1.0, +12.0], Holm-adjusted p = 0.23). For gamma = 35 it invests 26%
  instead of 73%, at the same return (2.0% vs 1.9%) with half the volatility, a third of the loss-limit breaches
  (1.0% vs 3.8%) and less than half the drawdown (5.8% vs 13.4%).
- Giving DeepPPP a cash option closes most of the earlier gap to it (-15.6 to -5.2 on 1000 stocks).
- No strategy is significantly better than cash over these 286 weeks.

The final runs with 3-seed forecasters and 3-seed policies are in §18.9, and the test years in §18.10.

### 18.7 What the previews exposed, and the fix: a skill gate (guarantee C3) and a new return forecaster

**What went wrong.** The first v2 design trusted the deep return forecast through its previous-year rank IC. The
previews (§18.6) show the cost of that:

- The forecast is weak and unstable: IC +0.012 on average, +0.049 in 2015, then -0.025 in 2016.
- Markowitz with the forecast is worse than without it: average CE -1.8 vs +0.7 %/yr on 500 stocks and -5.8 vs
  +0.0 on 1000. Weekly turnover rises from 2% to 28% for gamma = 3.
- The mechanism is one bad hand-over: 2015's IC of 0.049 became the weight for all of 2016, the year the forecast
  failed. A weight taken from one year of a noisy statistic follows luck.

**The idea: use a learned signal only while a sequential test certifies its skill** (`panel/skill.py`).

- Each finished week gives one observation: the forecast's realized rank IC `x_v`, a number in [-1, 1].
- A running bet tracks the evidence: `M_w = prod (1 + lambda_v x_v)`, where the stake `lambda_v` in [0, 0.75] is
  set from earlier weeks only (mean / (variance + mean^2), starting from a prior of 26 weeks of zero IC).
- The gate is open at decision `w` iff `M_w >= 1 / 0.10`. While open, the forecast is scaled by its mean IC over
  all finished weeks, shrunk toward 0 by 52 weeks of zero IC and clipped to [0, 0.10]. While closed, the weight is 0.
- The level (10%), the cap and the two priors were fixed before any run with the gate; none is tuned.

**Guarantee C3.** If the forecast has no skill, i.e. `E[x_v | earlier weeks] <= 0` in every week, then `M` is a
non-negative supermartingale starting at 1, so by Ville's inequality the probability that the gate is open in any
week, over any horizon, is at most 10%. No distribution or independence assumption is needed, because a rank IC
is bounded. C3 does not say how fast a skilled forecast is admitted: with a weekly IC of 0.02 and a standard
deviation of 0.1 that takes years. The construction is the test martingale of "testing by betting" (Shafer 2021;
Waudby-Smith and Ramdas 2024).

**What is new and what is not** (five searches; not exhaustive):
- **Not new: watching a signal and switching it off.** CUSUM control charts monitor a manager's alpha (Philips,
  Yashchin and Stein 2003), and practitioners use SPRT and CUSUM rules to retire strategies. Those rules control
  the false-alarm rate over a planned horizon and decide when to *stop* using a signal already trusted.
- **Not new: e-processes in finance.** E-backtesting (Wang, Wang and Ziegel, arXiv 2209.00991) tests VaR and
  expected-shortfall forecasts with e-processes. It checks risk forecasts for a regulator; it does not decide
  whether a portfolio may use a return forecast.
- **Not new: holding back when the forecast is uncertain.** Portfolios built on neural-network confidence
  intervals show a "non-participation" region (arXiv 2503.00549). The interval comes from the model, not from a
  sequential test of realized skill, and has no time-uniform guarantee.
- **Not found in any of them:** an *admission* rule with a guarantee that holds at every week at once (a forecast
  without skill is ever used with probability at most 10%), placed inside a portfolio policy, and shared by a
  family of investors so that it keeps their ordering (C1). That combination is the claim: "to our knowledge".

**Where it enters.**
- **Our ranker:** the forecast's tilt feature is zeroed while the gate is closed, when the policy decides and when
  walk-forward scores it. Training rollouts see the feature in every week, so its tilt weight is learned from the
  whole history. The gate is one number shared by all investors of a family, so C1 and C2 are unchanged.
- **A fair baseline:** "Markowitz + deep risk + gated deep returns" uses the same gate and scale. The ungated
  version stays in the table.
- **Ablation:** "Certified, return forecast without the skill gate".

**What the gate would have done with the preview forecast** (1000 stocks; a replay, computed after the previews):

| Year | Forecast IC | Gate open (share of weeks) | Mean weight with the gate | Weight without (previous-year IC) |
|---|---|---|---|---|
| 2012-2014 | +0.012, +0.023, +0.018 | 0% | 0 | up to 0.023 |
| 2015 | +0.049 | 53% | 0.010 | 0.018 |
| 2016 | -0.025 | 52% | 0.009 | 0.049 |
| 2017 | -0.005 | 0% | 0 | 0 |
| 2018 | +0.012 | 0% | 0 | 0 |
| 2019 | +0.005 | 23% | 0.003 | 0.012 |
| 2020 (to June) | +0.058 | 39% | 0.005 | 0.005 |

The gate does not foresee the bad year: it opened in mid-2015 and was still open for half of 2016. It limits the
damage (a weight about five times smaller in 2016) and closes itself for 2017.

**A better return forecaster, the second half of the fix** (`panel/forecast.py`). The gate only decides when to
trust the forecast; the forecast itself also changed:

- **Target:** the residual return: log return minus beta x SPY's, divided by the stock's 60-day volatility, minus
  its industry mean (2-digit SIC from EDGAR, industries with 5+ stocks), z-scored. The old target was the raw
  return minus the universe mean, which is mostly market and industry noise.
- **Two horizons, one head each:** the holding week and the next 20 trading days. The 4-week label is less noisy
  and changes slowly. The forecast is the average of the two heads' cross-sectional z-scores.
- **No leak through the longer label:** a label is used only if its window ends by the first decision of the next
  block (fit, early-stopping year, forecast year).

**The aggressive investors' gap, examined and left alone.** For gamma = 3 on 1000 stocks, ours and Markowitz +
deep risk earn the same over 2015-2019 (summed weekly returns 0.51 vs 0.48). The whole gap is the first half of
2020: ours cut to 14-48% invested during the COVID crash and re-entered slowly. That is one event, so nothing was
tuned on it.

**Results with the gate and the new forecaster** (1-seed preview, 1000 stocks, `experiments/v2_preview2_1000/`).

Return forecaster, rank IC against the raw weekly return, 2012-2020: +0.019 on average (old: +0.012), negative
in 2016 (-0.011; old -0.025) and 2019 (-0.000). Against the residual return it is positive in all 9 years
(+0.019 to +0.049, mean +0.034).

Average CE over the 7 investors, %/yr, 2015-01 to 2020-06:

| Strategy | Old forecaster, no gate | New forecaster |
|---|---|---|
| Markowitz + deep risk (no return forecast) | +0.0 | +0.0 |
| Markowitz + deep risk + deep returns (previous-year IC) | -5.8 | -2.7 |
| Markowitz + deep risk + gated deep returns | | -0.7 |
| Certified ranker v2 (ours; gated in the new run) | +1.6 | +1.6 |

Ours minus Markowitz + deep risk: +1.6 [-2.3, +6.8]. Consistency violations: 0.0% for ours, 83-94% for the others.
Share of weeks with the gate open: 2015 49%, 2016 65%, 2017 90%, 2018 100%, 2019 96%, 2020 96%.

What this shows:
- **The gate reduced the damage in this run.** The return forecast cost Markowitz 2.7 %/yr ungated and 0.7
  gated. Later runs were mixed (§18.9): on 500 stocks the gate made Markowitz worse.
- **The return forecast still does not pay.** Even gated, Markowitz is better without it (+0.0). The new forecast
  passes the skill test from 2017 on, so its skill is statistically real, but an IC near 0.02 does not cover the
  trading it causes at 10 bp.
- **Ours is unchanged** (+1.6 in both runs, the same choices by walk-forward): its linear tilt puts almost no
  weight on the return forecast, so neither the new forecaster nor the gate moves it. Its lead comes from the
  shared mix, the exposure head and the deep risk forecast.
- The ablation "ours without the gate" is in the final runs, not in this preview.

### 18.8 Limits that remain

- Survivor-biased universe (FNSPID prices; EDGAR's current tickers only), crash days with |log return| > 1 set
  to 0 in the main repo's panel.
- XBRL EPS is not split-adjusted (SUE is clipped to +-10); 8-K item 2.02 exists from 2004 on.
- No exclusion (ESG) investor on the panel (no sector tags); DLPO is not run on the panel (fixed asset list).
- The main repo's own tables still use its fixed 5-day holding period.

### 18.9 Final development runs (3 seeds, with ablations)

Run with `scripts/run_final_dev.sh`. Forecasters: news + earnings, 3 seeds, refit yearly 2012-2023
(`deep_price_news_earn.npz`). Evaluation: 2015-01 to 2020-06, 286 weeks. Folders: `experiments/v2_dev_500`,
`v2_dev_1000`, `v2_dev_1000_cost25` (25 bp cost beyond the 500 most traded stocks).

**Forecasters** (1000 stocks, 2012-2020): volatility rank IC 0.616 for the GRU, 0.566 for HAR, 0.519 for trailing
volatility; the GRU has the lowest QLIKE in 9 of 9 years. Return rank IC +0.020 (negative in 2016 and 2019);
against the industry-neutral return +0.037, positive in 9 of 9 years.

**The same forecasters on prices only** (3 seeds, `deep_price.npz`): volatility rank IC 0.601 (0.616 with news
and earnings), QLIKE gain over HAR 0.058 (0.105), return rank IC +0.018 (+0.020). News and earnings improve the
risk forecast in 8 of 9 years (all but 2020) and leave the return forecast unchanged.

**Average CE over the 7 investors, %/yr:**

| Strategy | 500 | 1000 | 1000, 25 bp |
|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 |
| SPY + cash | +0.3 | +0.3 | +0.3 |
| Markowitz, Ledoit-Wolf | -1.8 | -2.2 | -2.3 |
| Markowitz + HAR risk | -0.3 | -0.5 | -0.6 |
| Markowitz + deep risk (reference) | +0.7 | +0.3 | +0.1 |
| Markowitz + deep risk + deep returns | -0.2 | -4.1 | -5.0 |
| Markowitz + deep risk + gated deep returns | -1.5 | -2.2 | -2.7 |
| Certified ranker v2 (trained) | +1.3 | +1.8 | +1.6 |
| Certified, untrained (structure only) | **+1.9** | **+2.9** | |
| Certified, without the skill gate | +1.3 | +1.8 | |
| Certified, without news | +1.2 | +1.7 | |
| Certified, without earnings | +1.5 | +1.9 | |
| Certified, HAR risk, no return forecast | +1.0 | +1.3 | |
| Certified, v1 inputs (prices, Ledoit-Wolf) | +1.0 | +1.8 | |
| DeepPPP as published | -14.0 | -14.8 | -15.6 |
| DeepPPP + cash | -6.5 | -4.5 | -4.9 |

**Differences** (95% interval), from `deltas.csv` and `vs_ours.csv`:

| | 500 | 1000 |
|---|---|---|
| Untrained minus Markowitz + deep risk | +1.2 [-1.3, +4.1] | +2.6 [-0.5, +6.6] |
| Trained minus Markowitz + deep risk | +0.6 [-1.8, +3.4] | +1.5 [-2.1, +6.4] |
| Trained minus untrained | -0.6 [-1.8, +0.6] | -1.1 [-2.9, +0.9] |
| Trained minus "without the gate" | +0.0 [-0.0, +0.0] | -0.0 [-0.0, +0.0] |
| Trained minus "without news" | +0.1 [-0.6, +0.9] | +0.1 [-0.5, +0.9] |
| Trained minus "without earnings" | -0.1 [-0.9, +0.7] | -0.1 [-0.7, +0.5] |
| Gated minus ungated Markowitz returns | -1.3 | +1.9 |

With 25 bp costs: trained minus Markowitz + deep risk +1.5 [-2.1, +6.4].

**Untrained minus Markowitz + deep risk, by investor (1000 stocks; Holm-adjusted p):** gamma = 3: -1.3
[-7.8, +5.8]; 5: -0.9 [-5.5, +5.3]; 9: +2.6 [-1.2, +7.8]; 18: +3.9 [+0.9, +7.0], p = 0.06; 26: +4.5 [+1.3, +7.8],
p = 0.06; 35: +5.9 [+2.3, +9.8], p = 0.03; loss-averse: +3.5 [-0.7, +9.2].

**By year (1000 stocks, average CE):**

| | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 |
|---|---|---|---|---|---|---|
| Markowitz + deep risk | -7.0 | +9.6 | +10.0 | -11.2 | +10.5 | -20.9 |
| Untrained | -4.9 | +11.7 | +11.5 | -9.4 | +13.9 | -14.0 |
| Trained | -4.5 | +9.9 | +7.1 | -8.0 | +11.1 | -12.1 |

**Consistency violations (stock measure):** ours, every version: 0.0%. Markowitz: 94%. DeepPPP: 98.0%.
DeepPPP + cash: 95.7% (500), 94.6% (1000).

**Skill gate, share of weeks open 2015-2020:** 500 stocks: 15, 40, 19, 19, 4, 0%. 1000 stocks: 51, 65, 90, 100,
96, 96%.

What this shows:
- **The structure is the result.** The untrained policy is ahead of the best baseline in both universes and in
  every year on 1000 stocks. Every trained variant is behind it.
- **Training costs a little.** The trained ranker trades more (turnover 7.9% a week against 3.3% for gamma = 9)
  and holds less stock (26% against 54% invested for gamma = 35).
- **News, earnings and the gate make no measurable difference to the policy.**
- **The return forecast hurts Markowitz** in both universes. The gate halves the loss on 1000 stocks and adds to
  it on 500, where gated is significantly worse than no forecast (-2.2 [-4.1, -0.3]).
- **The 1000-stock lead does not come from cheap trading in small stocks.**
- Selection caveat: the untrained variant is one of seven, picked after seeing these runs. It was also the best
  in stage 1 (§6) and in the 1-seed preview. The test years did not confirm it as the best variant (§18.10).

### 18.10 Test years (2021-01-08 to 2023-12-15, 154 weeks, 3 seeds)

Run once with `scripts/run_test.sh`, after `experiments/PREREGISTERED.md` was committed (06a4a8a).
Folders: `experiments/v2_test_500`, `v2_test_1000`.

**Average CE over the seven investors, % per year:**

| Strategy | 500 | 1000 |
|---|---|---|
| All cash | +2.2 | +2.2 |
| SPY + cash | +1.7 | +1.7 |
| Markowitz, Ledoit-Wolf | -6.6 | -5.4 |
| Markowitz + HAR risk | -8.2 | -9.4 |
| Markowitz + deep risk (registered opponent) | -7.2 | -7.7 |
| Markowitz + deep risk + deep returns | -10.6 | -8.5 |
| Markowitz + deep risk + gated deep returns | -7.2 | -7.2 |
| Certified ranker v2 (trained) | -4.5 | -4.4 |
| Certified, untrained (registered primary) | -6.1 | -8.4 |
| Certified, without the skill gate | -4.5 | -4.4 |
| Certified, without news | -4.2 | -3.7 |
| Certified, without earnings | -5.3 | -5.1 |
| Certified, HAR risk, no return forecast | -6.2 | -6.0 |
| Certified, v1 inputs (prices, Ledoit-Wolf) | -4.6 | -1.4 |
| DeepPPP as published | -15.4 | -12.3 |
| DeepPPP + cash | -2.3 | -1.1 |

**Differences** (95% interval), from `deltas.csv` and `vs_ours.csv`:

| | 500 | 1000 |
|---|---|---|
| **Untrained minus Markowitz + deep risk (primary)** | **+1.1 [-0.8, +3.1], p = 0.27** | -0.7 [-3.9, +3.2], p = 0.70 |
| Trained minus Markowitz + deep risk | +2.8 [+0.4, +5.4], p = 0.03 | +3.3 [-0.1, +7.4], p = 0.09 |
| Trained minus untrained | +1.6 [+0.2, +3.4] | +4.0 [+1.7, +6.4] |
| Trained minus "without the gate" | -0.0 [-0.0, +0.0] | -0.0 [-0.0, +0.0] |
| Trained minus "without news" | -0.2 [-0.6, +0.1] | -0.7 [-1.3, -0.1] |
| Trained minus "without earnings" | +0.9 [+0.1, +1.8] | +0.8 [+0.1, +1.6] |
| Trained minus v1 inputs | +0.2 [-3.4, +3.6] | -2.9 [-7.5, +0.9] |
| Trained minus Markowitz + HAR | +3.8 [+0.7, +6.8] | +5.1 [+1.3, +9.7] |
| Trained minus Markowitz, Ledoit-Wolf | +2.1 [-1.9, +6.2] | +1.0 [-3.8, +6.0] |
| Trained minus DeepPPP as published | +10.9 [+0.9, +22.7] | +8.0 [-4.9, +23.1] |
| Trained minus DeepPPP + cash | -2.1 [-8.9, +4.5] | -3.2 [-11.3, +5.7] |
| Trained minus cash | -6.7 [-17.6, +4.4] | -6.6 [-13.4, +0.4] |
| Cash minus Markowitz + deep risk | +9.5 [-2.6, +21.8] | +9.9 [+0.9, +19.5] |

**Untrained minus Markowitz + deep risk, by investor (500 stocks):** gamma = 3: +3.5 [-1.3, +8.4]; 5: +3.1
[-0.5, +6.7]; 9: -0.2 [-3.6, +2.9]; 18: +0.1 [-3.4, +3.7]; 26: +0.2 [-3.1, +3.6]; 35: +0.4 [-2.4, +3.1];
loss-averse: +0.8 [-2.4, +4.1]. None significant after Holm correction. On 1000 stocks: -1.8 to +0.6, none
significant.

**Trained minus Markowitz + deep risk, by investor:** none significant after Holm correction. Closest: gamma =
35 on 1000 stocks, +7.9 [+2.1, +14.1], p = 0.09.

**By year (average CE):**

| | 500: 2021 | 2022 | 2023 | 1000: 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|
| All cash | +0.1 | +1.7 | +5.0 | +0.1 | +1.7 | +5.0 |
| SPY + cash | +8.7 | -14.4 | +11.2 | +8.7 | -14.4 | +11.2 |
| Markowitz + deep risk | +6.2 | -12.7 | -15.4 | +3.1 | -15.4 | -10.9 |
| Untrained | +6.4 | -11.6 | -13.3 | +1.2 | -14.7 | -11.8 |
| Trained | +6.8 | -11.5 | -8.8 | +2.8 | -10.6 | -5.2 |
| v1 inputs | +4.6 | -11.7 | -6.9 | +4.4 | -5.3 | -3.6 |
| DeepPPP + cash | +4.0 | -14.5 | +3.8 | +3.0 | -11.2 | +5.1 |

**Consistency violations (stock measure):** ours, every version: 0.0%. Markowitz: 85-94% (500), 94% (1000).
DeepPPP: 100.0%. DeepPPP + cash: 96.2% (500), 97.9% (1000).

**Weeks beyond the loss limit (range over investors):** ours 0-0.6% (500), 0-1.9% (1000); Markowitz + deep
risk 0-1.9%, 0-3.2%; DeepPPP as published 2.6-13.6%, 2.6-13.0%.

**Share invested, gamma = 35:** Markowitz + deep risk 55% / 92%; untrained 48% / 72%; trained 33% / 27%.

**Skill gate, share of weeks open 2021-2023:** 500 stocks: 0, 0, 0%. 1000 stocks: 2, 87, 98%.

What this shows:
- **The primary result is what was predicted on 500 stocks:** positive, not significant. On 1000 the sign
  flips within noise. The predicted larger gain for cautious investors did not appear.
- **The trained ranker beat the untrained structure,** the reverse of development. It holds much less stock
  for cautious investors, in a period when the stock mixes lost money. This is a secondary result and the
  primary was not changed.
- **The trained ranker is above every Markowitz version** in both universes, as in development.
- **Every stock strategy is below cash.** DeepPPP + cash is above ours, within noise; in development it was
  6 to 8 behind.
- **2023:** the low-risk mixes (Markowitz and ours) lost while SPY and DeepPPP + cash gained. Cause not tested.
- **Deep risk did not help Markowitz here:** Ledoit-Wolf scored above it in both universes, within noise. The
  v1-input ranker is the best certified variant on 1000 stocks.
- **Earnings helped the ranker a little (+0.9, +0.8); news did not.**
- **The gate** stayed closed on 500 stocks, where the ungated forecast cost Markowitz 3.4 %/yr.

**Forecasters on 2021-2023** (1000 stocks; scored after the test run from the saved forecasts with
`scripts/score_forecasts_test.py`; tables in `experiments/forecasters/`):

| | 2021 | 2022 | 2023 | Average |
|---|---|---|---|---|
| Volatility rank IC, GRU with news and earnings | 0.700 | 0.702 | 0.648 | 0.683 |
| Volatility rank IC, GRU on prices only | 0.691 | 0.699 | 0.623 | 0.671 |
| Volatility rank IC, HAR | 0.662 | 0.670 | 0.572 | 0.635 |
| Volatility rank IC, trailing | 0.630 | 0.635 | 0.521 | 0.596 |
| QLIKE gain over HAR, with news and earnings | 0.072 | 0.079 | 0.113 | 0.088 |
| QLIKE gain over HAR, prices only | 0.039 | 0.054 | 0.055 | 0.049 |
| Return rank IC (t) | +0.023 (0.8) | +0.056 (1.4) | -0.014 (-0.4) | +0.021 |
| Return rank IC, industry-neutral | +0.054 | +0.023 | +0.023 | +0.033 |

- The GRU has the lowest QLIKE in all three test years (12 of 12 overall); news and earnings improve it in all
  three (11 of 12 overall).
- The return forecast is unchanged: IC near +0.02, negative in 2023.
- The risk forecast was as accurate as in development, yet Markowitz with it did not beat Ledoit-Wolf: forecast
  accuracy did not carry over to portfolio value on these years.

### 18.11 Added after the test (no result above changed)

Everything here was run or computed after the test results were seen. The runs on the test years are post-hoc
and do not replace the primary result in §18.10.

**Notes on the results above.**
- **Consistency has two measures** (`consistency.csv`, columns `stock` and `variance`). §18.9 and §18.10 give
  the per-stock one. On predicted portfolio variance: ours 0.0% in every run; Markowitz versions 0.3-4.9%
  (dev 500), 0.0-6.4% (dev 1000), 0.0-1.1% (test 500), 0.0-4.1% (test 1000); DeepPPP as published 0.3-1.3%;
  DeepPPP + cash 11.1%, 13.3%, 1.9%, 0.9%.
- **The shared mix is Tobin's two-fund separation (1958).** The claim for C1 is that the architecture enforces
  it under costs, caps and learned parts.
- **The skill gate has no effect in our policy** (trained minus "without the gate" is 0.0 in all four runs):
  the policy's weight on the return forecast starts at zero and training runs 0 to 8 epochs.
- **Trained minus untrained on the test, by year:** 500 stocks +0.4, +0.1, +4.5; 1000 stocks +1.6, +4.1, +6.6.
  On 500 stocks the walk-forward chose 0 epochs for 2022 (`v2_test_500/ranker_choices.csv`).
- **"Without news" and "without earnings"** remove those features from the policy only. The deep risk forecast
  those runs use was still trained with both.
- **The return forecaster's loss** is minus the within-week Pearson correlation on the residual targets
  (`panel/forecast.py: neg_ic`); "listwise IC loss" in §18.4 means this. Rank IC is used only for scoring.
- **Two limits not listed in §18.8:** the forecasters never train on the most recent year (it is used only for
  early stopping), and the bootstrap intervals leave out variation between seeds.

**Post-hoc: the whole system on prices-only forecasts** (500 stocks, 3 seeds, `deep_price.npz`, no news or
earnings features in the policy; `experiments/posthoc_price_dev_500`, `posthoc_price_test_500`). Average CE:

| | Dev: with news and earnings | Dev: prices only | Test: with news and earnings | Test: prices only |
|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +2.2 | +2.2 |
| Markowitz, Ledoit-Wolf | -1.8 | -1.8 | -6.6 | -6.6 |
| Markowitz + HAR risk | -0.3 | -0.3 | -8.2 | -8.2 |
| Markowitz + deep risk | +0.7 | +0.5 | -7.2 | -8.1 |
| Markowitz + deep risk + deep returns | -0.2 | -0.3 | -10.6 | -8.8 |
| Certified, untrained | +1.9 | +2.3 | -6.1 | -7.5 |
| Certified ranker v2 (trained) | +1.3 | +2.0 | -4.5 | -7.3 |
| Certified, HAR risk, no return forecast | +1.0 | +1.6 | -6.2 | -3.6 |
| Certified, v1 inputs | +1.0 | +1.0 | -4.6 | -4.6 |

- Cash, Markowitz with Ledoit-Wolf or HAR risk, and the v1-input ranker use neither the deep forecasts nor
  news and earnings, and they match the main runs. "Certified, HAR risk, no return forecast" differs because in
  the main runs its policy still had the news and earnings features (17 stock features there, 9 here).
- Development: no difference from news and earnings. Test: 0.9 to 2.8 better with them; no interval, since the
  columns are separate runs. On prices only the walk-forward chose 0 epochs in all three test years.
- On prices only, test: trained minus "HAR risk, no return forecast" is -3.7 [-7.3, -0.3]; trained minus
  Markowitz + deep risk +0.8 [-1.9, +3.6]; trained minus untrained +0.2 [-0.5, +1.0].
- Skill gate open 0% in every year of both runs. Consistency violations for ours 0.0% on both measures.

**Error analysis of the risk forecast** (`scripts/error_analysis_forecasts.py`,
`experiments/forecasters/error_analysis.csv`; 1000 stocks, 2012-2023; QLIKE gain, mean ± standard error over weeks):

| Stock-weeks | Share | News and earnings over the GRU on prices | GRU on prices over HAR |
|---|---|---|---|
| All | 100% | +0.045 ± 0.003 | +0.056 ± 0.006 |
| Earnings release during the week | 8% | +0.604 ± 0.028 | +0.232 ± 0.028 |
| No earnings release | 92% | +0.002 ± 0.003 | +0.042 ± 0.006 |
| News in the last 5 days | 64% | +0.043 ± 0.003 | +0.057 ± 0.006 |
| No news in the last 5 days | 36% | +0.051 ± 0.004 | +0.056 ± 0.007 |
| Most / middle / least traded third | 33% each | +0.037 / +0.047 / +0.051 | +0.054 / +0.052 / +0.061 |
| Calmest / middle / most volatile third | 33% each | +0.050 / +0.048 / +0.037 | +0.046 / +0.055 / +0.066 |
| Development years / test years | 75% / 25% | +0.047 / +0.039 | +0.058 / +0.049 |

The gain from news and earnings is in earnings weeks; stocks with news gain no more than stocks without.

**Architecture comparison** (`scripts/architecture_table.py`, from the main repo's `runs.jsonl`; 500 stocks,
train 2010-2017, dev 2018, validation 2019-01 to 2020-06; 3 seeds; that pipeline's losses). Prices only:

| Encoder | Parameters | Volatility rank IC | NLL | Return rank IC: train / 2018 / validation |
|---|---|---|---|---|
| GRU | 38,914 | 0.586 ± 0.003 | -2.363 ± 0.011 | 0.017 / 0.028 / 0.015 |
| LSTM | 51,842 | 0.584 ± 0.003 | -2.364 ± 0.016 | 0.018 / 0.031 / 0.014 |
| Transformer | 71,490 | 0.575 ± 0.009 | -2.172 ± 0.124 | 0.014 / 0.017 / 0.029 |
| 1D CNN | 50,498 | 0.576 ± 0.009 | -2.379 ± 0.024 | 0.006 / 0.032 / 0.010 |
| Trailing volatility | 0 | 0.541 | -2.263 | |

With news in the sequence, the GRU's volatility rank IC is 0.580 ± 0.007 and its NLL -2.380 ± 0.026.
Learning-rate check (GRU, risk, seed 0): 1e-3 / 3e-4 / 1e-4 give a volatility rank IC of 0.587 / 0.597 / 0.581.

**Learning curves** (`scripts/learning_curves.py`, `experiments/forecasters/learning_curves.csv`,
`figures/fig6_learning_curves.png`; stage 2 forecasters with news and earnings, forecast year 2018, 1 seed,
15 epochs, no early stopping):
- Risk (QLIKE): training weeks -4.98 to -5.39, forecast year -4.97 to -5.31, most of it in the first epoch;
  the two stay about 0.07 apart. Early stopping would keep epoch 13.
- Return (correlation): training weeks 0.043 rising to 0.075; early-stopping year 2017 up to 0.065 at epoch 8,
  then falling; forecast year 2018 between 0.002 and 0.013 throughout. Early stopping would keep epoch 8.
