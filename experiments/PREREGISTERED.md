# Pre-registration of the test run (commit BEFORE running `scripts/run_test.sh`)

The 2021-01 to 2023-11 test years are used once. Everything below is fixed before seeing them. Once this file
is committed, nothing changes: not the code, the settings or the list of reported rows.

## Frozen

- Code: the commit that contains this file. `run.json` in each test folder records it.
- Commands: `scripts/run_test.sh`, exactly as written (500 and 1000 stocks, `--ablations --test`).
- Forecasts: `data/processed/forecasts/deep_price_news_earn.npz` and `har.npz`, produced on 2026-12-02 by
  `scripts/run_final_dev.sh` (3 seeds, annual refits; the 2021-2023 forecasts come from models trained only on
  earlier years). They are not regenerated.
- Settings: `CertifiedConfig(batch_starts=16, steps_per_epoch=30, rollout_weeks=13)`. Walk-forward over the 3 years
  before each test year, candidates "learned" and "learned + risk-miss rule", 0-8 epochs, 3 seeds for the final
  models. DeepPPP: 3 seeds per investor.
- Investors: gamma = 3, 9, 18, 35; unseen gamma = 5, 26; loss-averse gamma = 9 (kappa = 0.1). Cost 10 bp, 10% cap.

## Primary result

- **Method:** "Certified, untrained (structure only)": the shared cost-aware mix built on the deep risk
  forecast, the fixed share-invested rule, no-trade bands and the loss-limit controller, with no training.
- **Opponent:** "Markowitz + deep risk", the strongest baseline on the development years; it reads the same risk
  forecasts.
- **Metric:** average CE over the 7 investors, method minus opponent, paired 4-week block bootstrap, 95% interval
  (row `average` in `deltas.csv`).
- **Universes:** 500 stocks (primary, chosen before any v2 result) and 1000 stocks (secondary; promoted after it
  scored best on the 2019-2020 validation weeks).
- **What we expect, from the development years:** a positive difference that is not significant on average, and
  a larger one for the cautious investors (gamma = 18, 26, 35).

## Secondary results (reported whatever they show)

- The trained certified ranker v2 against the same opponent, and against the untrained structure.
- Per-investor differences against the opponent, Holm-adjusted.
- Against "Markowitz + deep risk + deep returns" (the opponent first planned), DeepPPP as published and
  DeepPPP + cash.
- Consistency violations (stock and variance), loss-limit breach rates, turnover, maximum drawdown, CE by year.
- Ablations: without the skill gate, without news, without earnings, HAR risk without return forecast, v1 inputs.
- Forecasters: QLIKE and volatility IC (deep vs HAR vs trailing), return IC with t-statistic.

## Decisions taken on the development years (2015-2020) that this run does not revisit

- **The primary method changed from the trained ranker to its untrained structure.** In the 3-seed development
  runs the untrained structure scored higher in both universes (+1.9 against +1.3 on 500 stocks, +2.9 against
  +1.8 on 1000), as it had in stage 1 and in the 1-seed preview. It is one of seven variants and was chosen
  after seeing those results; the trained ranker stays as a secondary result.
- **The opponent changed from "Markowitz + deep risk + deep returns" to "Markowitz + deep risk".** The return
  forecast made Markowitz worse in every development run, so the version without it is the harder test.
- **Return forecaster v2** (industry-neutral, 1 and 4 weeks) replaced v1 after the first preview.
- **The skill gate** was added after the first preview. It changed nothing for our policy on the development
  years and had mixed effects on Markowitz.
- **News and earnings** stay in the forecasters. They made no measurable difference to the portfolios.
