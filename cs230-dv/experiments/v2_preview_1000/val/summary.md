# Panel results (development: 2015-01-02 to 2020-06-19, 286 weeks, 1000 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk + deep returns

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 |
| SPY + cash | +5.0 | -0.5 | +0.3 | +0.7 | +1.5 | +0.5 | -5.6 | +0.3 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | +5.7 | +2.2 | -5.4 | -10.3 | +4.3 | -8.4 | -3.4 | -2.2 |
| Markowitz + HAR risk | +8.7 | +1.4 | -3.5 | -6.7 | +6.3 | -5.3 | -4.0 | -0.5 |
| Markowitz + deep risk | +9.3 | +1.5 | -2.0 | -7.0 | +7.0 | -4.6 | -4.0 | +0.0 |
| Markowitz + deep risk + deep returns | -0.2 | -3.9 | -6.2 | -9.1 | -3.1 | -7.4 | -10.5 | -5.8 |
| Certified ranker v2 (ours) | +7.2 | +2.2 | +0.0 | -1.0 | +5.7 | -0.5 | -2.6 | +1.6 |
| DeepPPP (Simon et al. 2025), as published | +1.0 | -7.9 | -18.5 | -37.6 | -3.5 | -28.7 | -14.2 | -15.6 |
| DeepPPP + cash | +1.5 | -4.9 | -7.9 | -8.9 | -1.1 | -8.7 | -6.0 | -5.2 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: +0.5 [-6.7, +6.5] on average
- vs SPY + cash: +1.3 [-4.4, +7.2] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): +3.8 [-5.1, +18.5] on average
- vs Markowitz + HAR risk: +2.0 [-2.8, +9.4] on average
- vs Markowitz + deep risk: +1.5 [-2.4, +6.7] on average
- vs Markowitz + deep risk + deep returns: +7.4 [+1.5, +14.6] on average
- vs DeepPPP (Simon et al. 2025), as published: +17.2 [-0.9, +44.7] on average
- vs DeepPPP + cash: +6.7 [-2.6, +18.8] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 94.1%, variance 6.4%
- Markowitz + HAR risk: stock 94.4%, variance 3.1%
- Markowitz + deep risk: stock 94.3%, variance 1.0%
- Markowitz + deep risk + deep returns: stock 94.1%, variance 0.0%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- DeepPPP (Simon et al. 2025), as published: stock 93.9%, variance 0.1%
- DeepPPP + cash: stock 80.3%, variance 9.3%
