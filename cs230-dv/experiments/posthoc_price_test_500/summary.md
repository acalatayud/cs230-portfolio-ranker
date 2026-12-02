# Panel results (test: 2021-01-08 to 2023-12-15, 154 weeks, 500 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 |
| SPY + cash | +5.7 | +1.8 | +2.0 | +2.1 | +1.5 | +2.1 | -3.1 | +1.7 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | -4.1 | -7.5 | -7.0 | -4.1 | -3.6 | -6.0 | -13.8 | -6.6 |
| Markowitz + HAR risk | -8.8 | -8.9 | -5.9 | -4.2 | -9.3 | -5.2 | -15.4 | -8.2 |
| Markowitz + deep risk | -6.8 | -8.9 | -6.2 | -4.5 | -9.0 | -6.1 | -15.4 | -8.1 |
| Markowitz + deep risk + deep returns | -7.1 | -6.9 | -8.2 | -8.6 | -7.5 | -9.2 | -14.2 | -8.8 |
| Markowitz + deep risk + gated deep returns | -6.8 | -8.9 | -6.2 | -4.5 | -9.0 | -6.1 | -15.4 | -8.1 |
| Certified ranker v2 (ours) | -4.6 | -7.4 | -8.1 | -4.5 | -5.8 | -6.4 | -14.4 | -7.3 |
| Certified, untrained (structure only) | -5.0 | -8.1 | -8.4 | -4.3 | -6.2 | -6.3 | -13.9 | -7.5 |
| Certified, return forecast without the skill gate | -4.6 | -7.4 | -8.1 | -4.5 | -5.8 | -6.4 | -14.4 | -7.3 |
| Certified, HAR risk, no return forecast | -3.7 | -5.9 | -2.2 | +0.3 | -4.7 | -0.5 | -8.6 | -3.6 |
| Certified, v1 inputs (price only, Ledoit-Wolf) | -3.8 | -6.0 | -4.0 | -1.6 | -5.1 | -3.0 | -8.9 | -4.6 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: -9.6 [-20.9, +1.4] on average
- vs SPY + cash: -9.0 [-17.8, -1.3] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): -0.7 [-5.6, +4.0] on average
- vs Markowitz + HAR risk: +0.9 [-2.6, +4.5] on average
- vs Markowitz + deep risk: +0.8 [-1.9, +3.6] on average
- vs Markowitz + deep risk + deep returns: +1.5 [-5.4, +8.2] on average
- vs Markowitz + deep risk + gated deep returns: +0.8 [-1.9, +3.6] on average
- vs Certified, untrained (structure only): +0.2 [-0.5, +1.0] on average
- vs Certified, return forecast without the skill gate: +0.0 [+0.0, +0.0] on average
- vs Certified, HAR risk, no return forecast: -3.7 [-7.3, -0.3] on average
- vs Certified, v1 inputs (price only, Ledoit-Wolf): -2.7 [-6.6, +1.1] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 84.8%, variance 0.0%
- Markowitz + HAR risk: stock 90.9%, variance 1.0%
- Markowitz + deep risk: stock 92.1%, variance 2.4%
- Markowitz + deep risk + deep returns: stock 93.7%, variance 0.1%
- Markowitz + deep risk + gated deep returns: stock 92.1%, variance 2.4%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- Certified, untrained (structure only): stock 0.0%, variance 0.0%
- Certified, return forecast without the skill gate: stock 0.0%, variance 0.0%
- Certified, HAR risk, no return forecast: stock 0.0%, variance 0.0%
- Certified, v1 inputs (price only, Ledoit-Wolf): stock 0.0%, variance 0.0%

Skill gate on the return forecast (open when the test rejects 'no skill' at 10%): share of weeks open by year: 2021 0%, 2022 0%, 2023 0%
