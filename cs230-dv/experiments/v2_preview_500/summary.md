# Panel results (development: 2015-01-02 to 2020-06-19, 286 weeks, 500 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk + deep returns

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 |
| SPY + cash | +5.0 | -0.5 | +0.3 | +0.7 | +1.5 | +0.5 | -5.6 | +0.3 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | +6.7 | +0.3 | -5.5 | -6.1 | +4.0 | -6.4 | -5.6 | -1.8 |
| Markowitz + HAR risk | +6.7 | +1.5 | -2.4 | -3.9 | +4.5 | -4.6 | -4.0 | -0.3 |
| Markowitz + deep risk | +7.9 | +2.9 | -1.0 | -3.3 | +4.5 | -3.3 | -2.6 | +0.7 |
| Markowitz + deep risk + deep returns | +3.5 | +0.4 | -2.9 | -4.6 | +1.7 | -5.1 | -5.7 | -1.8 |
| Certified ranker v2 (ours) | +6.0 | +2.8 | -0.7 | -1.5 | +5.8 | -1.4 | -2.3 | +1.2 |
| DeepPPP (Simon et al. 2025), as published | +2.2 | -8.3 | -17.7 | -37.9 | -1.4 | -27.1 | -12.8 | -14.7 |
| DeepPPP + cash | +1.5 | -2.5 | -10.0 | -14.4 | -0.3 | -12.8 | -8.0 | -6.6 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: +0.2 [-7.5, +6.7] on average
- vs SPY + cash: +1.0 [-4.9, +6.4] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): +3.0 [-3.2, +12.2] on average
- vs Markowitz + HAR risk: +1.6 [-1.7, +5.7] on average
- vs Markowitz + deep risk: +0.5 [-2.1, +3.6] on average
- vs Markowitz + deep risk + deep returns: +3.0 [-1.1, +8.0] on average
- vs DeepPPP (Simon et al. 2025), as published: +15.9 [-1.0, +40.3] on average
- vs DeepPPP + cash: +7.9 [-2.4, +21.1] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 93.8%, variance 5.0%
- Markowitz + HAR risk: stock 94.0%, variance 2.3%
- Markowitz + deep risk: stock 92.4%, variance 1.0%
- Markowitz + deep risk + deep returns: stock 93.6%, variance 0.0%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- DeepPPP (Simon et al. 2025), as published: stock 98.0%, variance 0.4%
- DeepPPP + cash: stock 87.8%, variance 10.5%
