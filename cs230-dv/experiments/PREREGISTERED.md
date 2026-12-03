# Pre-registration of the test run (fill in and commit BEFORE running `--split test`)

The 2021-01 to 2023-11 test years are used once. Everything below is fixed before seeing them. Once this file
is committed, nothing changes: not the code, the settings or the list of reported rows.

## Frozen

- Code: git commit `__________` (this file's commit).
- Commands: `scripts/run_test.sh`, exactly as written. It runs `train.py` then `evaluate.py --split test` on
  `experiments/simple_500` and `experiments/simple_1000`, with their committed `params.json`.
- Forecasts: `forecasts/deep_risk_price.npz` (`experiments/forecasters/gru_risk_price`) and `forecasts/har.npz`,
  from `build_forecasts.py` run once (annual refits; the 2021-2023 forecasts come from models trained only on
  earlier years).
- Our policy: the simple policy (`panel/simple.py`). It has no trained parameters besides the GRU risk
  forecaster:
  - the shared mix is the cost-aware Markowitz portfolio built with those forecasts (gamma = 9, 10% cap);
  - the share invested is `min(1, rho / gamma)`, lowered for loss aversion;
  - no-trade bands of 1% (mix) and 2% (share), and the loss-limit controller (eta = 1).
- Ablations (500 stocks), as in `simple_500/params.json`:
  - HAR risk;
  - Ledoit-Wolf risk;
  - no bands;
  - no controller;
  - the learned certified ranker v2: walk-forward over the 3 years before each test year, candidates "learned"
    and "learned + risk-miss rule", 0-8 epochs, 3 seeds.
- DeepPPP: 3 seeds per investor.
- Investors: gamma = 3, 9, 18, 35; unseen gamma = 5, 26; loss-averse gamma = 9 (kappa = 0.1). Cost 10 bp, 10% cap.

## Primary result

- **Metric:** average CE over the 7 investors, the simple policy minus "Markowitz + deep risk". "Markowitz + deep
  risk" is the strongest baseline on the development years, and it reads the same GRU risk forecasts. Paired
  4-week block bootstrap, 95% interval.
- **Universes:** 500 stocks (primary, chosen before any v2 result) and 1000 stocks (secondary).

## Secondary results (reported whatever they show)

- Per-investor differences against the strongest baseline, Holm-adjusted.
- Against DeepPPP as published and DeepPPP + cash.
- Consistency violations (stock and variance), loss-limit breach rates, turnover, maximum drawdown.
- The ablations listed above, including the learned certified ranker v2.
- Risk forecasters: QLIKE and volatility IC (GRU vs HAR vs trailing).

## Decisions taken on the development years (2015-2020) that this run does not revisit

- **Our method changed from the learned certified ranker v2 to the simple policy, after the development
  previews.** In the 500-stock ablation preview (`v2_preview2_500_ablations`), the untrained structure scored
  +1.8 against +1.2 for the trained ranker. No input or learned component (news, earnings, return forecast,
  skill gate, stock tilt, learned exposure and band heads) improved the result measurably. The simple policy is
  that untrained structure in closed form. The learned ranker stays in the test run as an ablation.
- The return forecaster and the skill gate are left out of the test run. Even gated, the return forecast lowered
  Markowitz's score after costs on the development years.
- (fill in after the development runs: the simple policy's development numbers from `simple_500/val/` and
  `simple_1000/val/`, and any setting changed after them, and why)
