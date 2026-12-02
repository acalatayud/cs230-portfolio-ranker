# Panel results (development: 2015-01-02 to 2020-06-19, 286 weeks, 1000 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 |
| SPY + cash | +5.0 | -0.5 | +0.3 | +0.7 | +1.5 | +0.5 | -5.6 | +0.3 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | +5.7 | +2.2 | -5.4 | -10.3 | +4.3 | -8.4 | -3.4 | -2.2 |
| Markowitz + HAR risk | +8.7 | +1.4 | -3.5 | -6.7 | +6.3 | -5.3 | -4.0 | -0.5 |
| Markowitz + deep risk | +10.6 | +2.5 | -1.4 | -6.0 | +7.7 | -4.0 | -2.9 | +0.9 |
| Markowitz + deep risk + deep returns | +5.8 | +0.9 | -2.1 | -8.0 | +3.0 | -5.2 | -5.1 | -1.5 |
| Markowitz + deep risk + gated deep returns | +8.1 | +1.6 | -1.2 | -6.4 | +5.5 | -3.8 | -3.9 | -0.0 |
| Certified ranker v2 (ours) | +7.2 | +3.6 | +0.6 | -1.6 | +6.6 | -0.7 | -0.6 | +2.2 |
| DeepPPP (Simon et al. 2025), as published | +1.9 | -7.7 | -18.3 | -37.2 | -3.0 | -26.9 | -13.4 | -14.9 |
| DeepPPP + cash | +2.9 | -3.1 | -9.5 | -7.0 | +0.1 | -7.8 | -5.4 | -4.2 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: +1.1 [-6.5, +7.2] on average
- vs SPY + cash: +1.9 [-3.8, +7.2] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): +4.4 [-3.9, +17.8] on average
- vs Markowitz + HAR risk: +2.6 [-2.0, +9.1] on average
- vs Markowitz + deep risk: +1.2 [-2.4, +6.2] on average
- vs Markowitz + deep risk + deep returns: +3.7 [-1.9, +10.9] on average
- vs Markowitz + deep risk + gated deep returns: +2.2 [-1.7, +7.2] on average
- vs DeepPPP (Simon et al. 2025), as published: +17.1 [-0.3, +43.0] on average
- vs DeepPPP + cash: +6.4 [-2.4, +16.0] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 94.1%, variance 5.7%
- Markowitz + HAR risk: stock 94.4%, variance 2.6%
- Markowitz + deep risk: stock 94.4%, variance 0.7%
- Markowitz + deep risk + deep returns: stock 94.4%, variance 0.0%
- Markowitz + deep risk + gated deep returns: stock 94.3%, variance 0.8%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- DeepPPP (Simon et al. 2025), as published: stock 95.9%, variance 2.6%
- DeepPPP + cash: stock 93.1%, variance 9.8%

Skill gate on the return forecast (open when the test rejects 'no skill' at 10%): share of weeks open by year: 2015 0%, 2016 25%, 2017 0%, 2018 8%, 2019 0%, 2020 0%
