# Ideas tested

The ideas this project tried, what each one is, and what happened. Numbers for stage 2 are from the 3-seed
development runs (2015-01 to 2020-06, 1000 stocks unless stated); `final_report.md` has the full tables.

## Ideas that are ours

### 1. One stock mix for all investors (consistency by construction)

- **Idea.** Every investor holds the same mix of stocks. Only the share invested differs, and it can only fall
  as the investor gets more cautious.
- **Why.** Methods that optimize each investor separately can give a cautious investor more of a stock than an
  aggressive one. That is hard to explain to either client.
- **Result.** 0% consistency violations, against 94-98% for Markowitz and DeepPPP. No cost in score: this
  structure, with no training, has the highest average score (+2.9 %/yr against +0.3 for the best baseline;
  difference +2.6 [-0.5, +6.6]), is ahead in 6 of 6 years, and is significantly better for cautious investors
  (gamma = 35: +5.9 [+2.3, +9.8]).
- **Why it holds.** Each portfolio is `x_i * p`. If `x_i <= x_j`, then investor `i` holds no more of any stock
  than investor `j`. The network, the no-trade bands and the loss caps all keep that order.
- **Prior work.** Networks conditioned on risk aversion exist (DeepPPP; preference-conditioned reinforcement
  learning). We found none that guarantees the order between investors.

### 2. Loss limits that keep the order

- **Idea.** After losses, a controller lowers the cap on each investor's share invested. Caps are applied in
  order of caution, so idea 1 still holds.
- **Result.** For the most cautious investor: 2.8% of weeks beyond the loss limit (1.7% for the trained
  version), against 4.2% for Markowitz.
- **Why it holds.** The cap follows an adaptive-conformal update, which bounds the breach rate at
  `alpha + (log(1/L) + eta) / (eta T)` for any sequence of returns.
- **Prior work.** Conformal control of risk exists for one decision-maker. Coupling it across investors is new
  to our knowledge.

### 3. Skill gate: use a forecast only while it has proven skill

- **Idea.** Each week, score the return forecast by its rank correlation with what happened. Keep a running bet
  on "this forecast has skill". Use the forecast only while the bet's winnings reach 10.
- **Why.** A weak forecast trusted blindly cost Markowitz 4.4 %/yr.
- **Result.** Mixed. For Markowitz the gate cut the loss in two runs (1000 stocks: -4.1 to -2.2 %/yr; prices
  only, 1 seed: -1.5 to -0.0) and added to it in one (500 stocks: -0.2 to -1.5), where it was closed while the
  forecast worked and open when it failed. It did not change our own policy's score in any run. So it is a safeguard with
  a guarantee, not a source of gain.
- **Why it holds.** With no skill, the bet is a fair or losing game, and the chance of ever turning 1 into 10 is
  at most 10% (Ville's inequality).
- **Prior work.** CUSUM charts monitor a manager's alpha, and e-processes are used to test risk forecasts. We
  found no method that admits a learned return forecast into a portfolio this way. Based on a short search.

### 4. Starting from a cost-aware mix

- **Idea.** Build the shared mix from a Markowitz portfolio that already accounts for trading costs, then let the
  network adjust it.
- **Result.** Weekly turnover fell from 16% to 4% (37 stocks), with a significant gain of +2.7 %/yr.

### 5. Industry-neutral, two-horizon return target

- **Idea.** Train the return forecaster on the return with market and industry moves removed, over 1 and 4
  weeks, with labels masked so the 4-week label never reaches into the year being forecast.
- **Result.** Rank correlation rose from +0.012 to +0.020. Still too small to pay after costs.

## Ideas from the literature that we tested

| Idea | Source | Result here |
|---|---|---|
| FinBERT news sentiment as an input | Araci 2019; many forecasting papers | Improves the risk forecast in 8 of 9 years; does not improve the portfolios |
| Earnings dates and earnings surprise as inputs | Post-earnings drift literature | Tested together with news: same result |
| GRU on 60 days of prices for volatility | Standard sequence model | Beats the HAR model in 9 of 9 years |
| HAR volatility model | Corsi 2009 | A strong classical reference |
| Network trained directly on investor utility | DeepPPP (Simon, Weibels and Zimmermann) | As published, fails cautious investors because it cannot hold cash; with cash it is still behind ours |
| LSTM portfolio trained on the Sharpe ratio | Zhang, Zohren and Roberts 2020 | Behind ours for cautious investors (37 stocks) |
| Goal conditioning by FiLM and attention | Preference-conditioned policies | Overfits; worse than the baseline |
| No-trade bands | No-Transaction Band Network 2021 | Kept, shared across investors |
| Walk-forward model selection | Standard in finance | Better than choosing on one year |

## What did not work

- Predicting weekly returns well enough to earn money after 10 bp costs.
- Training the policy: the untrained structure scores +1.9 %/yr on 500 stocks and +2.9 on 1000; the trained one
  +1.3 and +1.8.
- The skill gate as a way to improve results: it helped in two runs and hurt in one.
- Bigger policy networks: better in training, worse later.
- Consistency by penalty: it never reached zero violations.
- News and earnings as a way to improve the portfolios.
- A significant lead over the best baseline on average: the lead is significant only for cautious investors.

## Still to test

- Smaller forecasters (1 layer, 32 units).
- The 2021-2023 test years, once.
