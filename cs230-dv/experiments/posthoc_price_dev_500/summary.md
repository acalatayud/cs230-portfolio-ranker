# Panel results (development: 2015-01-02 to 2020-06-19, 286 weeks, 500 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 |
| SPY + cash | +5.0 | -0.5 | +0.3 | +0.7 | +1.5 | +0.5 | -5.6 | +0.3 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | +6.7 | +0.3 | -5.5 | -6.1 | +4.0 | -6.4 | -5.6 | -1.8 |
| Markowitz + HAR risk | +6.7 | +1.5 | -2.4 | -3.9 | +4.5 | -4.6 | -4.0 | -0.3 |
| Markowitz + deep risk | +7.9 | +2.2 | -1.2 | -3.1 | +4.1 | -3.2 | -3.2 | +0.5 |
| Markowitz + deep risk + deep returns | +7.1 | +2.2 | -1.7 | -5.5 | +4.1 | -5.0 | -3.7 | -0.3 |
| Markowitz + deep risk + gated deep returns | +7.9 | +2.2 | -1.2 | -3.1 | +4.1 | -3.2 | -3.2 | +0.5 |
| Certified ranker v2 (ours) | +7.6 | +4.2 | -0.2 | -1.7 | +5.9 | -1.0 | -0.8 | +2.0 |
| Certified, untrained (structure only) | +7.5 | +4.2 | +0.3 | -0.4 | +5.6 | -0.3 | -1.0 | +2.3 |
| Certified, return forecast without the skill gate | +7.6 | +4.2 | -0.2 | -1.7 | +5.9 | -1.0 | -0.8 | +2.0 |
| Certified, HAR risk, no return forecast | +6.3 | +2.8 | -0.5 | -0.6 | +5.3 | -0.5 | -1.4 | +1.6 |
| Certified, v1 inputs (price only, Ledoit-Wolf) | +5.9 | +2.0 | -0.8 | -1.1 | +4.7 | -1.0 | -2.6 | +1.0 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: +0.9 [-7.2, +7.6] on average
- vs SPY + cash: +1.7 [-4.0, +6.8] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): +3.8 [-2.1, +12.1] on average
- vs Markowitz + HAR risk: +2.3 [-0.8, +5.8] on average
- vs Markowitz + deep risk: +1.5 [-1.3, +4.5] on average
- vs Markowitz + deep risk + deep returns: +2.3 [-2.0, +7.6] on average
- vs Markowitz + deep risk + gated deep returns: +1.5 [-1.3, +4.5] on average
- vs Certified, untrained (structure only): -0.3 [-1.9, +1.4] on average
- vs Certified, return forecast without the skill gate: +0.0 [-0.0, +0.0] on average
- vs Certified, HAR risk, no return forecast: +0.4 [-1.4, +2.2] on average
- vs Certified, v1 inputs (price only, Ledoit-Wolf): +1.0 [-1.7, +3.9] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 93.8%, variance 5.2%
- Markowitz + HAR risk: stock 94.0%, variance 0.9%
- Markowitz + deep risk: stock 94.4%, variance 1.6%
- Markowitz + deep risk + deep returns: stock 94.3%, variance 0.0%
- Markowitz + deep risk + gated deep returns: stock 94.4%, variance 1.6%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- Certified, untrained (structure only): stock 0.0%, variance 0.0%
- Certified, return forecast without the skill gate: stock 0.0%, variance 0.0%
- Certified, HAR risk, no return forecast: stock 0.0%, variance 0.0%
- Certified, v1 inputs (price only, Ledoit-Wolf): stock 0.0%, variance 0.0%

Skill gate on the return forecast (open when the test rejects 'no skill' at 10%): share of weeks open by year: 2015 0%, 2016 0%, 2017 0%, 2018 0%, 2019 0%, 2020 0%
