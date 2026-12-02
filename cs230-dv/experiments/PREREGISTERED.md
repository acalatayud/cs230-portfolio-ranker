# Pre-registration of the test run (fill in and commit BEFORE running `--test`)

The 2021-01 to 2023-11 test years are used once. Everything below is fixed before seeing them. Once this file
is committed, nothing changes: not the code, the settings or the list of reported rows.

## Frozen

- Code: git commit `__________` (this file's commit).
- Commands: `scripts/run_test.sh`, exactly as written (500 and 1000 stocks, `--ablations --test`).
- Forecasts: `data/processed/forecasts/deep_price_news_earn.npz` and `har.npz`, from `panel/forecast.py` run once
  (annual refits; the 2021-2023 forecasts come from models trained only on earlier years).
- Settings: `CertifiedConfig(batch_starts=16, steps_per_epoch=30, rollout_weeks=13)`. Walk-forward over the 3 years
  before each test year, candidates "learned" and "learned + risk-miss rule", 0-8 epochs, 3 seeds for the final
  models. DeepPPP: 3 seeds per investor.
- Investors: gamma = 3, 9, 18, 35; unseen gamma = 5, 26; loss-averse gamma = 9 (kappa = 0.1). Cost 10 bp, 10% cap.

## Primary result

- **Metric:** average CE over the 7 investors, certified ranker v2 minus "Markowitz + deep risk" (the strongest
  baseline on the development years; it reads the same deep risk forecasts). Paired 4-week block bootstrap, 95%
  interval.
- **Also reported:** the comparison first planned, against "Markowitz + deep risk + deep returns". It was
  replaced as the primary opponent after the development previews, because it was the weaker of the two
  (the return forecast raised its turnover); the switch makes the primary test harder for us, not easier.
- **Universes:** 500 stocks (primary, chosen before any v2 result) and 1000 stocks (secondary; promoted after it
  scored best on the 2019-2020 validation weeks, which the report states).

## Secondary results (reported whatever they show)

- Per-investor differences against the strongest baseline, Holm-adjusted.
- Against DeepPPP as published and DeepPPP + cash.
- Consistency violations (stock and variance), loss-limit breach rates, turnover, maximum drawdown.
- Ablations: untrained structure, without news, without earnings, HAR risk without return forecast, v1 inputs.
- Forecasters: QLIKE and volatility IC (deep vs HAR vs trailing), return IC with t-statistic.

## Decisions taken on the development years (2015-2020) that this run does not revisit

- (fill in: e.g. which forecast file, whether the ablations changed anything, any setting changed after the
  development run and why)
