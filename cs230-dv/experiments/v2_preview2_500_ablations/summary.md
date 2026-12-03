# Panel results (development: 2015-01-02 to 2020-06-19, 286 weeks, 500 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 |
| SPY + cash | +5.0 | -0.5 | +0.3 | +0.7 | +1.5 | +0.5 | -5.6 | +0.3 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | +6.7 | +0.3 | -5.5 | -6.1 | +4.0 | -6.4 | -5.6 | -1.8 |
| Markowitz + HAR risk | +6.7 | +1.5 | -2.4 | -3.9 | +4.5 | -4.6 | -4.0 | -0.3 |
| Markowitz + deep risk | +7.9 | +2.9 | -1.0 | -3.3 | +4.5 | -3.3 | -2.6 | +0.7 |
| Markowitz + deep risk + deep returns | +8.0 | +2.6 | -2.3 | -4.8 | +4.8 | -4.8 | -3.4 | +0.0 |
| Markowitz + deep risk + gated deep returns | +3.7 | +1.2 | -1.3 | -4.0 | +1.4 | -4.1 | -4.5 | -1.1 |
| Certified ranker v2 (ours) | +6.0 | +2.8 | -0.8 | -1.5 | +5.8 | -1.4 | -2.3 | +1.2 |
| Certified, untrained (structure only) | +7.9 | +2.6 | -0.1 | -0.6 | +5.0 | -0.8 | -1.4 | +1.8 |
| Certified, return forecast without the skill gate | +6.0 | +2.8 | -0.8 | -1.5 | +5.8 | -1.4 | -2.3 | +1.2 |
| Certified, without news | +7.0 | +3.0 | -1.1 | -1.4 | +5.9 | -1.3 | -2.2 | +1.4 |
| Certified, without earnings | +6.1 | +2.8 | -0.2 | -2.0 | +5.8 | -1.4 | -1.8 | +1.3 |
| Certified, HAR risk, no return forecast | +6.0 | +2.5 | -1.0 | -2.5 | +5.1 | -1.8 | -1.8 | +0.9 |
| Certified, v1 inputs (price only, Ledoit-Wolf) | +5.9 | +1.8 | -1.7 | -1.2 | +4.6 | -1.6 | -3.3 | +0.7 |
| DeepPPP (Simon et al. 2025), as published | +2.6 | -7.9 | -17.1 | -36.6 | -1.6 | -27.2 | -12.4 | -14.3 |
| DeepPPP + cash | +1.8 | -2.5 | -10.6 | -13.9 | -0.0 | -12.0 | -7.9 | -6.4 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: +0.2 [-7.5, +6.6] on average
- vs SPY + cash: +1.0 [-5.0, +6.4] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): +3.0 [-3.2, +12.1] on average
- vs Markowitz + HAR risk: +1.5 [-1.8, +5.7] on average
- vs Markowitz + deep risk: +0.5 [-2.1, +3.5] on average
- vs Markowitz + deep risk + deep returns: +1.2 [-2.9, +6.2] on average
- vs Markowitz + deep risk + gated deep returns: +2.3 [-1.0, +6.3] on average
- vs Certified, untrained (structure only): -0.6 [-1.7, +0.7] on average
- vs Certified, return forecast without the skill gate: +0.0 [-0.0, +0.0] on average
- vs Certified, without news: -0.2 [-1.1, +0.9] on average
- vs Certified, without earnings: -0.1 [-1.2, +1.0] on average
- vs Certified, HAR risk, no return forecast: +0.3 [-2.1, +2.7] on average
- vs Certified, v1 inputs (price only, Ledoit-Wolf): +0.6 [-2.2, +3.3] on average
- vs DeepPPP (Simon et al. 2025), as published: +15.5 [-1.0, +39.5] on average
- vs DeepPPP + cash: +7.7 [-2.4, +20.8] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 93.8%, variance 5.0%
- Markowitz + HAR risk: stock 94.0%, variance 2.3%
- Markowitz + deep risk: stock 92.4%, variance 1.0%
- Markowitz + deep risk + deep returns: stock 94.3%, variance 0.6%
- Markowitz + deep risk + gated deep returns: stock 93.2%, variance 0.3%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- Certified, untrained (structure only): stock 0.0%, variance 0.0%
- Certified, return forecast without the skill gate: stock 0.0%, variance 0.0%
- Certified, without news: stock 0.0%, variance 0.0%
- Certified, without earnings: stock 0.0%, variance 0.0%
- Certified, HAR risk, no return forecast: stock 0.0%, variance 0.0%
- Certified, v1 inputs (price only, Ledoit-Wolf): stock 0.0%, variance 0.0%
- DeepPPP (Simon et al. 2025), as published: stock 98.0%, variance 0.2%
- DeepPPP + cash: stock 86.7%, variance 8.6%

Skill gate on the return forecast (open when the test rejects 'no skill' at 10%): share of weeks open by year: 2015 15%, 2016 40%, 2017 2%, 2018 25%, 2019 8%, 2020 0%
