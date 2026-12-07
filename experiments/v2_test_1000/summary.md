# Panel results (test: 2021-01-08 to 2023-12-15, 154 weeks, 1000 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 |
| SPY + cash | +5.7 | +1.8 | +2.0 | +2.1 | +1.5 | +2.1 | -3.1 | +1.7 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | -2.4 | -4.0 | -5.5 | -7.2 | -3.7 | -6.1 | -8.7 | -5.4 |
| Markowitz + HAR risk | -7.2 | -8.7 | -8.5 | -10.8 | -7.5 | -9.9 | -13.5 | -9.4 |
| Markowitz + deep risk | -4.9 | -6.9 | -7.2 | -8.8 | -5.8 | -8.3 | -11.9 | -7.7 |
| Markowitz + deep risk + deep returns | -5.9 | -7.3 | -8.0 | -8.6 | -6.8 | -8.6 | -14.2 | -8.5 |
| Markowitz + deep risk + gated deep returns | -5.5 | -6.0 | -6.7 | -8.5 | -4.7 | -7.8 | -11.4 | -7.2 |
| Certified ranker v2 (ours) | -3.6 | -5.3 | -4.6 | -1.0 | -4.2 | -2.4 | -9.5 | -4.4 |
| Certified, untrained (structure only) | -4.5 | -7.7 | -9.0 | -9.8 | -5.2 | -9.9 | -12.6 | -8.4 |
| Certified, return forecast without the skill gate | -3.6 | -5.3 | -4.6 | -1.0 | -4.2 | -2.4 | -9.5 | -4.4 |
| Certified, without news | -3.6 | -5.1 | -3.3 | -0.2 | -4.1 | -1.3 | -8.2 | -3.7 |
| Certified, without earnings | -4.1 | -6.0 | -5.6 | -1.7 | -4.7 | -3.4 | -10.4 | -5.1 |
| Certified, HAR risk, no return forecast | -4.3 | -5.7 | -6.4 | -4.7 | -4.9 | -5.8 | -10.1 | -6.0 |
| Certified, v1 inputs (price only, Ledoit-Wolf) | +0.1 | -1.4 | -1.4 | -1.2 | -0.5 | -1.3 | -4.4 | -1.4 |
| DeepPPP (Simon et al. 2025), as published | -7.5 | -7.9 | -11.7 | -23.0 | -7.1 | -16.5 | -12.5 | -12.3 |
| DeepPPP + cash | +1.5 | -1.4 | -1.4 | -2.0 | +1.6 | -2.4 | -3.7 | -1.1 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: -6.6 [-13.4, +0.4] on average
- vs SPY + cash: -6.1 [-14.0, +1.9] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): +1.0 [-3.8, +6.0] on average
- vs Markowitz + HAR risk: +5.1 [+1.3, +9.7] on average
- vs Markowitz + deep risk: +3.3 [-0.1, +7.4] on average
- vs Markowitz + deep risk + deep returns: +4.1 [-4.5, +14.5] on average
- vs Markowitz + deep risk + gated deep returns: +2.9 [-2.9, +8.9] on average
- vs Certified, untrained (structure only): +4.0 [+1.7, +6.4] on average
- vs Certified, return forecast without the skill gate: -0.0 [-0.0, +0.0] on average
- vs Certified, without news: -0.7 [-1.3, -0.1] on average
- vs Certified, without earnings: +0.8 [+0.1, +1.6] on average
- vs Certified, HAR risk, no return forecast: +1.6 [-1.0, +4.5] on average
- vs Certified, v1 inputs (price only, Ledoit-Wolf): -2.9 [-7.5, +0.9] on average
- vs DeepPPP (Simon et al. 2025), as published: +8.0 [-4.9, +23.1] on average
- vs DeepPPP + cash: -3.2 [-11.3, +5.7] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 94.4%, variance 4.1%
- Markowitz + HAR risk: stock 93.9%, variance 1.6%
- Markowitz + deep risk: stock 93.9%, variance 0.1%
- Markowitz + deep risk + deep returns: stock 94.4%, variance 0.0%
- Markowitz + deep risk + gated deep returns: stock 93.9%, variance 0.2%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- Certified, untrained (structure only): stock 0.0%, variance 0.0%
- Certified, return forecast without the skill gate: stock 0.0%, variance 0.0%
- Certified, without news: stock 0.0%, variance 0.0%
- Certified, without earnings: stock 0.0%, variance 0.0%
- Certified, HAR risk, no return forecast: stock 0.0%, variance 0.0%
- Certified, v1 inputs (price only, Ledoit-Wolf): stock 0.0%, variance 0.0%
- DeepPPP (Simon et al. 2025), as published: stock 100.0%, variance 0.3%
- DeepPPP + cash: stock 97.9%, variance 0.9%

Skill gate on the return forecast (open when the test rejects 'no skill' at 10%): share of weeks open by year: 2021 2%, 2022 87%, 2023 98%
