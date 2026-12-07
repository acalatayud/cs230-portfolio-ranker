# Panel results (development: 2015-01-02 to 2020-06-19, 286 weeks, 1000 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 |
| SPY + cash | +5.0 | -0.5 | +0.3 | +0.7 | +1.5 | +0.5 | -5.6 | +0.3 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | +5.7 | +2.2 | -5.5 | -10.4 | +4.2 | -8.5 | -3.5 | -2.3 |
| Markowitz + HAR risk | +8.6 | +1.2 | -3.7 | -7.0 | +6.2 | -5.6 | -4.2 | -0.6 |
| Markowitz + deep risk | +9.6 | +1.8 | -2.0 | -7.1 | +7.0 | -4.8 | -3.7 | +0.1 |
| Markowitz + deep risk + deep returns | +1.8 | -3.5 | -5.2 | -9.4 | -1.2 | -7.7 | -10.1 | -5.0 |
| Markowitz + deep risk + gated deep returns | +5.2 | -0.1 | -4.6 | -8.8 | +3.1 | -7.5 | -6.3 | -2.7 |
| Certified ranker v2 (ours) | +7.3 | +2.9 | -0.1 | -1.7 | +5.6 | -0.8 | -2.1 | +1.6 |
| DeepPPP (Simon et al. 2025), as published | +1.1 | -7.7 | -18.9 | -38.7 | -3.0 | -28.3 | -14.0 | -15.6 |
| DeepPPP + cash | +1.5 | -4.8 | -8.9 | -7.3 | -1.1 | -7.2 | -6.8 | -4.9 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: +0.5 [-7.1, +6.9] on average
- vs SPY + cash: +1.3 [-4.3, +6.7] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): +3.9 [-4.6, +18.0] on average
- vs Markowitz + HAR risk: +2.2 [-2.3, +9.1] on average
- vs Markowitz + deep risk: +1.5 [-2.1, +6.4] on average
- vs Markowitz + deep risk + deep returns: +6.6 [+0.2, +14.9] on average
- vs Markowitz + deep risk + gated deep returns: +4.3 [-2.9, +13.5] on average
- vs DeepPPP (Simon et al. 2025), as published: +17.2 [-0.2, +43.6] on average
- vs DeepPPP + cash: +6.5 [-2.2, +17.7] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 94.1%, variance 6.4%
- Markowitz + HAR risk: stock 94.4%, variance 3.0%
- Markowitz + deep risk: stock 94.4%, variance 0.6%
- Markowitz + deep risk + deep returns: stock 94.4%, variance 0.0%
- Markowitz + deep risk + gated deep returns: stock 94.0%, variance 0.2%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- DeepPPP (Simon et al. 2025), as published: stock 98.0%, variance 0.5%
- DeepPPP + cash: stock 94.6%, variance 13.3%

Skill gate on the return forecast (open when the test rejects 'no skill' at 10%): share of weeks open by year: 2015 51%, 2016 65%, 2017 90%, 2018 100%, 2019 96%, 2020 96%
