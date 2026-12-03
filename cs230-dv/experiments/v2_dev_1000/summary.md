# Panel results (development: 2015-01-02 to 2020-06-19, 286 weeks, 1000 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 |
| SPY + cash | +5.0 | -0.5 | +0.3 | +0.7 | +1.5 | +0.5 | -5.6 | +0.3 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | +5.7 | +2.2 | -5.4 | -10.3 | +4.3 | -8.4 | -3.4 | -2.2 |
| Markowitz + HAR risk | +8.7 | +1.4 | -3.5 | -6.7 | +6.3 | -5.3 | -4.0 | -0.5 |
| Markowitz + deep risk | +9.7 | +2.0 | -1.8 | -6.8 | +7.1 | -4.5 | -3.6 | +0.3 |
| Markowitz + deep risk + deep returns | +3.2 | -2.6 | -4.5 | -8.8 | +0.0 | -7.1 | -9.2 | -4.1 |
| Markowitz + deep risk + gated deep returns | +6.0 | +0.4 | -4.2 | -8.4 | +3.7 | -7.1 | -5.8 | -2.2 |
| Certified ranker v2 (ours) | +7.4 | +3.1 | +0.2 | -1.5 | +5.8 | -0.6 | -1.9 | +1.8 |
| Certified, untrained (structure only) | +8.4 | +4.6 | +2.0 | -0.9 | +6.2 | -0.0 | -0.1 | +2.9 |
| Certified, return forecast without the skill gate | +7.4 | +3.1 | +0.2 | -1.5 | +5.8 | -0.6 | -1.9 | +1.8 |
| Certified, without news | +7.0 | +3.1 | +0.1 | -1.4 | +5.3 | -0.9 | -1.6 | +1.7 |
| Certified, without earnings | +7.6 | +3.1 | +0.3 | -1.6 | +5.9 | -0.6 | -1.7 | +1.9 |
| Certified, HAR risk, no return forecast | +5.5 | +2.2 | -0.1 | -0.5 | +4.7 | -0.3 | -2.2 | +1.3 |
| Certified, v1 inputs (price only, Ledoit-Wolf) | +7.2 | +2.1 | +0.0 | -0.6 | +5.8 | -0.3 | -1.8 | +1.8 |
| DeepPPP (Simon et al. 2025), as published | +1.7 | -7.0 | -17.9 | -37.7 | -2.2 | -27.3 | -13.1 | -14.8 |
| DeepPPP + cash | +2.2 | -4.4 | -8.6 | -6.9 | -0.7 | -6.8 | -6.4 | -4.5 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: +0.7 [-6.9, +7.0] on average
- vs SPY + cash: +1.5 [-4.1, +6.9] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): +4.0 [-4.5, +18.1] on average
- vs Markowitz + HAR risk: +2.2 [-2.3, +9.1] on average
- vs Markowitz + deep risk: +1.5 [-2.1, +6.4] on average
- vs Markowitz + deep risk + deep returns: +5.9 [-0.6, +14.2] on average
- vs Markowitz + deep risk + gated deep returns: +4.0 [-3.2, +13.2] on average
- vs Certified, untrained (structure only): -1.1 [-2.9, +0.9] on average
- vs Certified, return forecast without the skill gate: -0.0 [-0.0, +0.0] on average
- vs Certified, without news: +0.1 [-0.5, +0.9] on average
- vs Certified, without earnings: -0.1 [-0.7, +0.5] on average
- vs Certified, HAR risk, no return forecast: +0.4 [-1.5, +2.5] on average
- vs Certified, v1 inputs (price only, Ledoit-Wolf): +0.0 [-3.2, +3.0] on average
- vs DeepPPP (Simon et al. 2025), as published: +16.6 [-0.9, +42.9] on average
- vs DeepPPP + cash: +6.3 [-2.5, +17.5] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 94.1%, variance 6.4%
- Markowitz + HAR risk: stock 94.4%, variance 3.0%
- Markowitz + deep risk: stock 94.4%, variance 0.6%
- Markowitz + deep risk + deep returns: stock 94.4%, variance 0.0%
- Markowitz + deep risk + gated deep returns: stock 94.0%, variance 0.2%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- Certified, untrained (structure only): stock 0.0%, variance 0.0%
- Certified, return forecast without the skill gate: stock 0.0%, variance 0.0%
- Certified, without news: stock 0.0%, variance 0.0%
- Certified, without earnings: stock 0.0%, variance 0.0%
- Certified, HAR risk, no return forecast: stock 0.0%, variance 0.0%
- Certified, v1 inputs (price only, Ledoit-Wolf): stock 0.0%, variance 0.0%
- DeepPPP (Simon et al. 2025), as published: stock 98.0%, variance 0.5%
- DeepPPP + cash: stock 94.6%, variance 13.3%

Skill gate on the return forecast (open when the test rejects 'no skill' at 10%): share of weeks open by year: 2015 51%, 2016 65%, 2017 90%, 2018 100%, 2019 96%, 2020 96%
