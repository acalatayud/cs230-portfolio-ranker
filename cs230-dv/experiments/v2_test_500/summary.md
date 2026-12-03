# Panel results (test: 2021-01-08 to 2023-12-15, 154 weeks, 500 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 | +2.2 |
| SPY + cash | +5.7 | +1.8 | +2.0 | +2.1 | +1.5 | +2.1 | -3.1 | +1.7 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | -4.1 | -7.5 | -7.0 | -4.1 | -3.6 | -6.0 | -13.8 | -6.6 |
| Markowitz + HAR risk | -8.8 | -8.9 | -5.9 | -4.2 | -9.3 | -5.2 | -15.4 | -8.2 |
| Markowitz + deep risk | -5.9 | -6.6 | -7.2 | -4.6 | -6.8 | -6.2 | -13.1 | -7.2 |
| Markowitz + deep risk + deep returns | -11.3 | -7.9 | -10.8 | -9.6 | -8.5 | -10.7 | -15.4 | -10.6 |
| Markowitz + deep risk + gated deep returns | -5.9 | -6.6 | -7.2 | -4.6 | -6.8 | -6.2 | -13.1 | -7.2 |
| Certified ranker v2 (ours) | -2.3 | -6.6 | -4.2 | -1.4 | -3.5 | -2.5 | -10.7 | -4.5 |
| Certified, untrained (structure only) | -2.4 | -6.9 | -7.1 | -4.2 | -3.6 | -6.0 | -12.4 | -6.1 |
| Certified, return forecast without the skill gate | -2.3 | -6.6 | -4.2 | -1.4 | -3.5 | -2.5 | -10.7 | -4.5 |
| Certified, without news | -2.3 | -6.1 | -3.9 | -1.3 | -3.4 | -2.4 | -10.1 | -4.2 |
| Certified, without earnings | -2.3 | -6.5 | -5.1 | -3.0 | -3.5 | -4.3 | -12.7 | -5.3 |
| Certified, HAR risk, no return forecast | -3.7 | -6.4 | -6.9 | -3.5 | -4.7 | -5.1 | -12.9 | -6.2 |
| Certified, v1 inputs (price only, Ledoit-Wolf) | -3.8 | -6.0 | -4.0 | -1.6 | -5.1 | -3.0 | -8.9 | -4.6 |
| DeepPPP (Simon et al. 2025), as published | -5.2 | -14.2 | -15.0 | -25.8 | -9.4 | -21.0 | -17.0 | -15.4 |
| DeepPPP + cash | +1.8 | -1.4 | -4.3 | -3.3 | +2.2 | -4.1 | -7.1 | -2.3 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: -6.7 [-17.6, +4.4] on average
- vs SPY + cash: -6.2 [-13.5, +1.0] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): +2.1 [-1.9, +6.2] on average
- vs Markowitz + HAR risk: +3.8 [+0.7, +6.8] on average
- vs Markowitz + deep risk: +2.8 [+0.4, +5.4] on average
- vs Markowitz + deep risk + deep returns: +6.1 [-1.2, +15.2] on average
- vs Markowitz + deep risk + gated deep returns: +2.8 [+0.4, +5.4] on average
- vs Certified, untrained (structure only): +1.6 [+0.2, +3.4] on average
- vs Certified, return forecast without the skill gate: -0.0 [-0.0, +0.0] on average
- vs Certified, without news: -0.2 [-0.6, +0.1] on average
- vs Certified, without earnings: +0.9 [+0.1, +1.8] on average
- vs Certified, HAR risk, no return forecast: +1.7 [-1.4, +4.8] on average
- vs Certified, v1 inputs (price only, Ledoit-Wolf): +0.2 [-3.4, +3.6] on average
- vs DeepPPP (Simon et al. 2025), as published: +10.9 [+0.9, +22.7] on average
- vs DeepPPP + cash: -2.1 [-8.9, +4.5] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 84.8%, variance 0.3%
- Markowitz + HAR risk: stock 90.9%, variance 1.1%
- Markowitz + deep risk: stock 91.1%, variance 1.0%
- Markowitz + deep risk + deep returns: stock 94.3%, variance 0.0%
- Markowitz + deep risk + gated deep returns: stock 91.1%, variance 1.0%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- Certified, untrained (structure only): stock 0.0%, variance 0.0%
- Certified, return forecast without the skill gate: stock 0.0%, variance 0.0%
- Certified, without news: stock 0.0%, variance 0.0%
- Certified, without earnings: stock 0.0%, variance 0.0%
- Certified, HAR risk, no return forecast: stock 0.0%, variance 0.0%
- Certified, v1 inputs (price only, Ledoit-Wolf): stock 0.0%, variance 0.0%
- DeepPPP (Simon et al. 2025), as published: stock 100.0%, variance 1.3%
- DeepPPP + cash: stock 96.2%, variance 1.9%

Skill gate on the return forecast (open when the test rejects 'no skill' at 10%): share of weeks open by year: 2021 0%, 2022 0%, 2023 0%
