# Panel results (development: 2015-01-02 to 2020-06-19, 286 weeks, 500 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 |
| SPY + cash | +5.0 | -0.5 | +0.3 | +0.7 | +1.5 | +0.5 | -5.6 | +0.3 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | +6.7 | +0.3 | -5.5 | -6.1 | +4.0 | -6.4 | -5.6 | -1.8 |
| Markowitz + HAR risk | +6.7 | +1.5 | -2.4 | -3.9 | +4.5 | -4.6 | -4.0 | -0.3 |
| Markowitz + deep risk | +8.3 | +2.6 | -1.3 | -3.4 | +4.9 | -3.3 | -2.9 | +0.7 |
| Markowitz + deep risk + deep returns | +9.7 | +1.9 | -2.5 | -5.9 | +4.5 | -4.9 | -4.1 | -0.2 |
| Markowitz + deep risk + gated deep returns | +3.8 | +0.7 | -2.4 | -4.2 | +1.0 | -4.6 | -5.0 | -1.5 |
| Certified ranker v2 (ours) | +7.0 | +3.0 | -1.1 | -1.7 | +5.9 | -1.7 | -2.2 | +1.3 |
| Certified, untrained (structure only) | +8.1 | +3.0 | +0.1 | -0.7 | +5.1 | -0.8 | -1.3 | +1.9 |
| Certified, return forecast without the skill gate | +7.0 | +3.0 | -1.1 | -1.7 | +5.9 | -1.7 | -2.2 | +1.3 |
| Certified, without news | +7.1 | +2.9 | -1.4 | -1.8 | +5.8 | -1.7 | -2.3 | +1.2 |
| Certified, without earnings | +7.2 | +2.7 | -0.1 | -2.1 | +5.8 | -1.2 | -2.1 | +1.5 |
| Certified, HAR risk, no return forecast | +6.1 | +2.5 | -0.9 | -2.6 | +5.1 | -1.7 | -1.8 | +1.0 |
| Certified, v1 inputs (price only, Ledoit-Wolf) | +5.9 | +2.0 | -0.8 | -1.1 | +4.7 | -1.0 | -2.6 | +1.0 |
| DeepPPP (Simon et al. 2025), as published | +2.7 | -7.5 | -16.7 | -36.4 | -1.3 | -26.6 | -12.0 | -14.0 |
| DeepPPP + cash | +1.4 | -2.5 | -9.1 | -15.2 | +0.1 | -13.3 | -6.9 | -6.5 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: +0.3 [-7.8, +7.1] on average
- vs SPY + cash: +1.1 [-4.5, +6.1] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): +3.1 [-2.8, +11.9] on average
- vs Markowitz + HAR risk: +1.7 [-1.5, +5.4] on average
- vs Markowitz + deep risk: +0.6 [-1.8, +3.4] on average
- vs Markowitz + deep risk + deep returns: +1.5 [-2.8, +6.6] on average
- vs Markowitz + deep risk + gated deep returns: +2.9 [-0.4, +6.6] on average
- vs Certified, untrained (structure only): -0.6 [-1.8, +0.6] on average
- vs Certified, return forecast without the skill gate: +0.0 [-0.0, +0.0] on average
- vs Certified, without news: +0.1 [-0.6, +0.9] on average
- vs Certified, without earnings: -0.1 [-0.9, +0.7] on average
- vs Certified, HAR risk, no return forecast: +0.4 [-1.7, +2.3] on average
- vs Certified, v1 inputs (price only, Ledoit-Wolf): +0.3 [-2.5, +3.0] on average
- vs DeepPPP (Simon et al. 2025), as published: +15.3 [-0.8, +38.7] on average
- vs DeepPPP + cash: +7.8 [-2.1, +21.0] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 93.8%, variance 4.9%
- Markowitz + HAR risk: stock 94.0%, variance 2.4%
- Markowitz + deep risk: stock 94.1%, variance 2.4%
- Markowitz + deep risk + deep returns: stock 94.4%, variance 0.3%
- Markowitz + deep risk + gated deep returns: stock 93.7%, variance 2.4%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- Certified, untrained (structure only): stock 0.0%, variance 0.0%
- Certified, return forecast without the skill gate: stock 0.0%, variance 0.0%
- Certified, without news: stock 0.0%, variance 0.0%
- Certified, without earnings: stock 0.0%, variance 0.0%
- Certified, HAR risk, no return forecast: stock 0.0%, variance 0.0%
- Certified, v1 inputs (price only, Ledoit-Wolf): stock 0.0%, variance 0.0%
- DeepPPP (Simon et al. 2025), as published: stock 98.0%, variance 0.3%
- DeepPPP + cash: stock 95.7%, variance 11.1%

Skill gate on the return forecast (open when the test rejects 'no skill' at 10%): share of weeks open by year: 2015 15%, 2016 40%, 2017 19%, 2018 19%, 2019 4%, 2020 0%
