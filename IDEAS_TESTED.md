# Ideas tested

The ideas this project tried, what each one is, and what happened. Stage 2 numbers are from the 3-seed runs:
development (2015-01 to 2020-06, 1000 stocks unless stated) and the test years (2021-2023, run once).
`docs/EXPERIMENTS_POLICY.md` has the full tables.

## Ideas that are ours

### 1. One stock mix for all investors (consistency by construction)

- **Idea.** Every investor holds the same mix of stocks. Only the share invested differs, and it can only fall
  as the investor gets more cautious.
- **Why.** Methods that optimize each investor separately can give a cautious investor more of a stock than an
  aggressive one. That is hard to explain to either client.
- **Result, development.** 0% consistency violations, against 94-98% for Markowitz and DeepPPP stock by stock
  (and 0-13% when measured on portfolio risk instead). No cost in
  score: this structure, with no training, has the highest average score (+2.9 %/yr against +0.3 for the best
  baseline; difference +2.6 [-0.5, +6.6]), is ahead in 6 of 6 years, and is significantly better for cautious
  investors (gamma = 35: +5.9 [+2.3, +9.8]).
- **Result, test.** Still 0% violations, against 85-100%. The pre-registered difference is +1.1 [-0.8, +3.1]
  on 500 stocks and -0.7 [-3.9, +3.2] on 1000: no cost, and no significant gain. The gain for cautious
  investors did not repeat.
- **Why it holds.** Each portfolio is `x_i * p`. If `x_i <= x_j`, then investor `i` holds no more of any stock
  than investor `j`. The network, the no-trade bands and the loss caps all keep that order.
- **Prior work.** One risky mix for everyone is Tobin's two-fund separation (1958); in theory Markowitz has
  it, and with costs, caps and learned parts it is lost. Networks conditioned on risk aversion exist (DeepPPP;
  preference-conditioned reinforcement learning). We found none that enforces the order between investors by
  architecture.

### 2. Loss limits that keep the order

- **Idea.** After losses, a controller lowers the cap on each investor's share invested. Caps are applied in
  order of caution, so idea 1 still holds.
- **Result.** For the most cautious investor: 2.8% of weeks beyond the loss limit (1.7% for the trained
  version), against 4.2% for Markowitz. On the test years: at most 1.9% for any investor, against up to 3.2%
  for Markowitz and 13.6% for DeepPPP as published.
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
  forecast worked and open when it failed. On the test years it stayed closed on 500 stocks, where the
  ungated forecast cost Markowitz 3.4 %/yr, and made no real difference on 1000. It did not change our own
  policy's score in any run: the policy's weight on the return forecast starts at zero and training is short,
  so it barely uses the forecast either way. So it is a safeguard for Markowitz with a guarantee, not a source
  of gain.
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
- **Result.** Rank correlation rose from +0.012 to +0.020. Still too small to pay after costs. The learning
  curves show why: the network fits a pattern that holds in the year after training and is gone a year later.

## Ideas from the literature that we tested

| Idea | Source | Result here |
|---|---|---|
| FinBERT news sentiment as an input | Araci 2019; many forecasting papers | No gain we can trace to it: stocks with news are forecast no better than stocks without, and news features in the policy add nothing |
| Earnings dates and earnings surprise as inputs | Post-earnings drift literature | This is where the risk forecast's gain comes from: +0.60 in QLIKE in weeks with an earnings release (8% of stock-weeks), zero elsewhere. As policy inputs: no effect in development, +0.9 %/yr on the test |
| News and earnings together, removed from the forecasts and the policy (post-hoc, 500 stocks) | This project | No difference in development; 1 to 3 %/yr worse without them on the test, not tested for significance |
| GRU on 60 days of prices for volatility | Standard sequence model | Beats the HAR model in 12 of 12 years, test years included. On the test, Markowitz with it still scored no better than with Ledoit-Wolf |
| GRU against LSTM, Transformer and 1D CNN | Main pipeline, 3 seeds each | Risk: the GRU ranks volatility best with the fewest parameters; the Transformer overfits. Returns: no reliable difference |
| HAR volatility model | Corsi 2009 | A strong classical reference |
| Network trained directly on investor utility | DeepPPP (Simon, Weibels and Zimmermann) | As published, fails cautious investors because it cannot hold cash. With cash it is behind ours in development and ahead on the test, neither significantly |
| LSTM portfolio trained on the Sharpe ratio | Zhang, Zohren and Roberts 2020 | Behind ours for cautious investors (37 stocks) |
| Goal conditioning by FiLM and attention | Preference-conditioned policies | Overfits; worse than the baseline |
| No-trade bands | No-Transaction Band Network 2021 | Kept, shared across investors |
| Walk-forward model selection | Standard in finance | Better than choosing on one year |

## What did not work

- Beating cash: every stock strategy scored below cash on the test years.
- Predicting weekly returns well enough to earn money after 10 bp costs.
- A stable answer on training the policy. Development: untrained +1.9 and +2.9, trained +1.3 and +1.8. Test:
  untrained -6.1 and -8.4, trained -4.5 and -4.4. The trained policy holds less stock, which paid when stocks
  fell.
- The skill gate as a way to improve results: mixed in development, a safeguard on the test.
- Bigger policy networks: better in training, worse later.
- Consistency by penalty: it never reached zero violations.
- News sentiment, as a way to improve either the forecasts or the portfolios.
- A significant lead for the pre-registered method: +1.1 [-0.8, +3.1] on the test. The development gain for
  cautious investors did not repeat.

## Still to test

- Smaller forecasters (1 layer, 32 units), and other learning rates in stage 2.
- The text of earnings calls.
- Why the low-risk stock mixes lost in 2023, a year the market rose.
