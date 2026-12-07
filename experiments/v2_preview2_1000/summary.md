# Panel results (development: 2015-01-02 to 2020-06-19, 286 weeks, 1000 stocks)

CE in %/yr (52 x mean weekly U); reference: Markowitz + deep risk

| Strategy | gamma=3 | gamma=9 | gamma=18 | gamma=35 | gamma=5 (unseen) | gamma=26 (unseen) | gamma=9, loss-averse | Average |
|---|---|---|---|---|---|---|---|---|
| All cash | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 | +1.1 |
| SPY + cash | +5.0 | -0.5 | +0.3 | +0.7 | +1.5 | +0.5 | -5.6 | +0.3 |
| Markowitz, Ledoit-Wolf (milestone plug-in) | +5.7 | +2.2 | -5.4 | -10.3 | +4.3 | -8.4 | -3.4 | -2.2 |
| Markowitz + HAR risk | +8.7 | +1.4 | -3.5 | -6.7 | +6.3 | -5.3 | -4.0 | -0.5 |
| Markowitz + deep risk | +9.3 | +1.5 | -2.0 | -7.0 | +7.0 | -4.6 | -4.0 | +0.0 |
| Markowitz + deep risk + deep returns | +5.4 | -1.2 | -3.3 | -7.9 | +2.1 | -6.5 | -7.5 | -2.7 |
| Markowitz + deep risk + gated deep returns | +7.4 | +2.6 | -3.1 | -7.6 | +5.8 | -6.3 | -3.6 | -0.7 |
| Certified ranker v2 (ours) | +7.3 | +2.2 | +0.1 | -1.0 | +5.7 | -0.5 | -2.6 | +1.6 |
| DeepPPP (Simon et al. 2025), as published | +1.6 | -7.1 | -18.5 | -37.7 | -2.8 | -27.1 | -13.5 | -15.0 |
| DeepPPP + cash | +3.4 | -4.5 | -7.1 | -9.0 | -0.7 | -7.3 | -5.8 | -4.4 |

Ours minus each (95% block-bootstrap interval; Holm-adjusted p across investors):

- vs All cash: +0.5 [-6.7, +6.5] on average
- vs SPY + cash: +1.3 [-4.4, +7.2] on average
- vs Markowitz, Ledoit-Wolf (milestone plug-in): +3.8 [-5.1, +18.5] on average
- vs Markowitz + HAR risk: +2.1 [-2.8, +9.4] on average
- vs Markowitz + deep risk: +1.6 [-2.3, +6.8] on average
- vs Markowitz + deep risk + deep returns: +4.3 [-1.9, +11.9] on average
- vs Markowitz + deep risk + gated deep returns: +2.3 [-4.6, +11.1] on average
- vs DeepPPP (Simon et al. 2025), as published: +16.6 [-1.1, +43.8] on average
- vs DeepPPP + cash: +6.0 [-3.0, +17.6] on average

Consistency violations (share of ordered investor pairs x weeks):

- Markowitz, Ledoit-Wolf (milestone plug-in): stock 94.1%, variance 6.4%
- Markowitz + HAR risk: stock 94.4%, variance 3.1%
- Markowitz + deep risk: stock 94.3%, variance 1.0%
- Markowitz + deep risk + deep returns: stock 94.4%, variance 0.0%
- Markowitz + deep risk + gated deep returns: stock 94.0%, variance 0.6%
- Certified ranker v2 (ours): stock 0.0%, variance 0.0%
- DeepPPP (Simon et al. 2025), as published: stock 93.9%, variance 0.7%
- DeepPPP + cash: stock 83.4%, variance 10.3%

Skill gate on the return forecast (open when the test rejects 'no skill' at 10%): share of weeks open by year: 2015 49%, 2016 65%, 2017 90%, 2018 100%, 2019 96%, 2020 96%
