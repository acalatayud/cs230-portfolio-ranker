## 10. A second family: small rankers that correct a Markowitz baseline

Sections 4 to 9 describe a policy that was designed first and trained second. While that was being built, the
other half of the team stayed with the idea the project had at the start: take a Markowitz portfolio and let a
network learn how to improve it. We call these models *rankers*. They use the same data, the same investors
and the same score as the rest of the report, but they live in the project's other pipeline, so this section
first says how that pipeline differs and then gives a selection of what we found. The earlier experiments are
written up in `EXPERIMENTS.md`, and the code for everything in this section is in `src/experiments/`.

We report them because they answer a question the certified policy leaves open: **does the architecture of the
policy network matter?** We tried a lot of them and the answer was no. What did help was not an architecture
at all but a small rule about how much to invest, and it turned out to be the same lever the trained certified
policy pulled on the test years (section 9.3).

### 10.1 The setup

```
 Daily prices, volume          Headlines
        |                          |
        |                    FinBERT (frozen)
        +------------+-------------+
                     |
       GRU risk forecaster (39,490 parameters)
         next week's volatility per stock
                     |
       Markowitz baseline, one portfolio per investor
         same expected return for every stock
                     |
       Ranker: two small corrections to that portfolio
         stock mix:  weight of stock i  x  exp(score_i)
         exposure:   share in stocks    x  k
                     |
       10% cap per stock, the rest in cash
```

**The baseline.** A Markowitz optimizer that is told every stock has the same expected return, so all it can do
is spread risk, with volatility forecasts from the GRU of the architecture comparison in section 8.1. It is the
same idea as "Markowitz + deep risk" in section 4.2, with an older forecaster that is trained once instead of
every January. On the development years the two are equally strong (section 10.4), so beating one is about as
hard as beating the other. We call it the main baseline, and we made a rule of leaving it exactly as it was at
the milestone: the ranker had to beat it, not a version of it we kept adjusting.

**The ranker.** It never builds a portfolio from nothing. It is handed the baseline's portfolio for one
investor and may change it in two ways. The *stock mix* correction multiplies each stock's weight by the
exponential of a score between -1 and +1, so a stock can at most be cut to about a third or tripled before the
weights are rescaled. The score comes from a network that sees nine numbers about the stock (two volatilities,
four past returns, beta, its largest recent daily move, its dollar volume), its weight in the baseline, what
the investor already holds, and the investor's risk aversion. The *exposure* correction multiplies the total
share in stocks by a factor `k` between 0.05 and 1.5, never beyond fully invested. Both corrections start at
zero, so an untrained ranker is exactly the baseline, and whatever it learns can be read as a difference from
it. Training maximizes the weekly utility of section 3 for all investors at once.

**What this pipeline does differently.**

- **Data.** The 500-stock universe, prices and headlines only. No earnings features.
- **Investors.** gamma = 3, 9, 18 and 35 in training, and each of the four again as a loss-averse investor
  (the same penalty on losses, kappa = 0.1). gamma = 5 and 26 are held back, as in section 6.4.
- **One fit, not a refit every January.** Train on 2010-2017, use 2018 for development and 2019-01 to 2020-06
  for validation. The test years are 2021-01 to 2023-11, 151 weeks.
- **Walk-forward folds for choosing between configurations.** One validation period of 76 weeks, most of it
  COVID, is not enough to choose anything. So we repeated the whole pipeline on earlier dates: train up to
  2012 and hold out 2014, train up to 2013 and hold out 2015, and so on, refitting the risk forecaster each
  time so that nothing sees its held-out year. That gave five held-out years, 2014-2018. Later we rebuilt the
  price history back to 1999 and added nine more, 2005-2013, which include 2008. Together with the validation
  period that is 15.5 years no model was fitted on. There are no headlines before 2009, so the earliest folds
  forecast risk from prices alone.
- **Own holdings.** Every number below is from a backtest in which the ranker carries its own portfolio from
  week to week and pays for its own trades, and the baseline is re-solved each week from what the ranker
  actually holds. (Training starts each week from the baseline's holdings, which is faster; the two can differ
  by a few points in a single year, so we only report the first.)
- **Holding periods are always five trading days.** In a holiday week the last day is then counted in two
  weeks. This is the flaw section 7 lists and the certified pipeline fixed; here it is on both sides of every
  difference. To see how much it matters we scored one strategy, Markowitz + deep risk, under both conventions
  on the same weeks: the average over investors moves by 0.2 %/yr.

### 10.2 Architectures: fifteen parameters were enough

At the end of November we went through the ways we could think of to make the ranker more powerful, fitting
each on every walk-forward fold: wider and deeper MLPs, residual networks, attention and DeepSets across the
stocks of a week, GRU, LSTM, CNN and Transformer encoders that read each stock's 60 days directly, different
ways of feeding in the investor (a hypernetwork, one head per investor), extra inputs (the forecasts
themselves, news, the forecaster's hidden state, market indicators), optimizers, schedules, weight averaging
and alternative training objectives. We tried many variants of each, and the table keeps five rankers: the
simple reference, two networks that show what size does, one sequence encoder, and the largest network again,
this time trained with a regularizer. The development columns are the 281 weeks from 2015-01 to 2020-06 that
this pipeline shares with section 8, with the same seven investors; the test column is the same seven
investors on 2021-2023, and it is an exploratory look, since only the two rankers of section 10.4 were
registered for the test.

@@T_ARCH@@

The Transformer comes out slightly ahead of the linear ranker in both columns, but not by more than the
noise, and it does not stay ahead when the period changes: over 2005-2018 the linear ranker, the GRU and the
Transformer are all within 0.3 %/yr of zero. The other encoders and the attention models behaved the same
way. The networks that stand out are the ones trained without any restraint, and they stand out by losing.

![Gain over the baseline on training weeks, on held-out weeks of the same years and on later years, against network size](figures/fig8_capacity.png)

The figure is the course's bias-and-variance diagnosis applied to this problem. As the stock-mix network grows
from 15 to 69,379 parameters, its gain on the weeks it was trained on rises from about +1 to +19 %/yr, so the
networks have no trouble fitting. But on weeks from the same years that were held out of training the gain
falls from +1.4 to -2.7, and on later years from +0.7 to -2.1. That is variance, not bias, and across the
optimizer settings we tried the relation was close to mechanical: the more a configuration gained on its
training weeks, the less it gained later (correlation -0.87). Early stopping only brings a large network back
to roughly where the linear one already is.

@@SIZES_SENTENCE@@

**Regularization.** We put the 64-unit network through the usual remedies and scored each on the held-out
years 2014-2018, where the unregularized network is at -2.5 %/yr and the linear ranker at +0.6. Dropout (0.3)
gets it to -1.8 and weight decay to -0.4 at best: each helps and neither is enough on its own. The best
combination of the two that a random search found (a 256-unit network, dropout 0.11, weight decay 0.008)
reached +0.6, the linear ranker's level. Batch normalization, layer normalization and weight averaging do
nothing or make it worse (-2.5 to -3.7). Two things reliably bring a large network back: stopping early on
training weeks that were held out (+0.6), and adding Gaussian noise to the stock features during training
(+1.2; for a linear model input noise is the same as a ridge penalty, Bishop 1995). The last row of the table
is the residual network trained with that noise. Trained freely it is the worst row; with noise it is level
with the linear ranker in development and somewhat ahead of it on the test years. That is as far as
regularization took us: it makes a big network safe, not better than a small one by more than the noise. And
the linear model's own stock tilt, toward 12-month momentum and away from volatile, high-beta and heavily
traded stocks, adds only +0.3 %/yr [-0.2, +0.8] once the exposure rule of the next section is in place.

### 10.3 The one thing that helped: reacting to the baseline's own risk misses

The useful finding came from looking at where the baseline goes wrong. Its forecasts for single stocks are
good, but the portfolios it builds turn out riskier than it expects:

| Realized variance divided by the variance the optimizer expected | gamma = 3 | 9 | 18 | 35 | Single stocks |
|---|---|---|---|---|---|
| Training years 2010-2017 | 0.97 | 1.05 | 1.47 | 1.68 | 0.99 |
| 2018 | 1.72 | 1.97 | 2.30 | 2.88 | 1.09 |
| 2019-01 to 2020-06 | 3.75 | 3.43 | 2.76 | 3.39 | 1.51 |
@@RISK_TEST@@

The reason is a well-known weakness of mean-variance optimization. The optimizer chooses among 500 stocks
using correlations estimated from one year of daily data, and it prefers combinations that look uncorrelated.
Some of them only look that way by chance, so the portfolio it picks is, on average, the one whose risk was
most underestimated. A cautious investor's share in stocks is roughly proportional to one over the variance,
so when the variance is understated by a factor of two the investor holds about twice the stock they should.

We decided not to repair the baseline and instead let the ranker correct for it. The signal is the baseline's
*risk miss*: over the last 13 and the last 26 weeks, the variance its own portfolio realized divided by the
variance it had forecast, in logs, using only returns up to the decision day. The rule multiplies the share
in stocks by `k`, with

    log k = -b * d + tanh( d * (c13 * miss13 + c26 * miss26) )

where `d` measures how cautious the investor is, starting at 0 for gamma = 3. That is three learned numbers
and no stock-mix correction. Two details are worth explaining.

- **Why it is "pinned".** With `d = 0` the least cautious investor always gets exactly the baseline. We added
  this after a failure: that investor is fully invested in almost every training week, so the data say nothing
  about what their multiplier should be, and in an unpinned rule it drifted to the ceiling. In 2008 the
  baseline sold stock for that investor and the unpinned rule bought it back, at a cost of 8.6 %/yr that year.
- **What it learned.** For the most cautious standard investor the fitted rule holds 85% of the baseline's
  stock position in a normal week, about half of it when both windows show risk one standard deviation above
  forecast, and 40% more than the baseline when they show it one below. The loss-averse version is far more
  defensive: 37% in a normal week and 14% after a miss. In both, and in every seed, the 26-week miss enters
  with the opposite sign and a third to 40% of the weight of the 13-week one, so a miss that is recent counts
  for more than one that has been there for half a year.

The closest thing in the literature is the volatility-managed portfolio of Moreira and Muir (2017), which
scales exposure by the inverse of recent realized variance. Ours scales it by how wrong the optimizer's own
forecast has been, and the size of the reaction is learned separately for each level of caution from the
investors' utility. Reacting to the VIX, to SPY volatility or to other windows (1, 4 or 52 weeks) was worse.

### 10.4 Results

**Development, on the weeks shared with section 8.** We reran the certified pipeline from its own code on our
machine and cut both pipelines to the same 281 weeks and seven investors. The rerun reproduced the main rows
of section 8.2 to within 0.3; the gated-returns row, which depends on exactly which weeks the gate is open,
moved by 0.9. CE in % per year:

@@T_DEV@@

The two Markowitz baselines land in the same place, both certified variants are 1.3 to 1.4 above them, and the
pinned rule is about 2.3 above. Paired week by week, the pinned rule minus the certified structure is
@@PIN_VS_STRUCTURE@@: the two families cannot be told apart. Most of the pinned rule's margin is at the cautious
end. For gamma = 18, 26 and 35 it is the only stock strategy in the table above zero, though still below cash,
which matches the remark in section 8.3 that nothing beat cash for the most cautious investors.

**Development, over all 15.5 held-out years** (mean of gamma = 3, 9, 18, 35, against the main baseline). The
pinned rule earns +1.1 %/yr [-0.6, +3.1] for standard investors and **+3.1 [+0.7, +5.8]** for loss-averse
ones, and for the loss-averse it is positive in each of the three sub-periods (+2.2 in 2005-2013, +3.2 in
2014-2018, +7.9 in 2019-2020H1). The linear ranker, our best model before the search, is at -0.9
[-3.3, +1.3]: its stock tilt helped a little after 2014 and hurt before.

When many configurations are tried, the best of them will look good by luck alone. White's reality
check (2000) asks exactly that: if no configuration were truly better than the baseline, how often would the
best of them score this high? Among the 43 loss-averse configurations that were run on all fourteen fold
years, the answer is 1.6% of the time, and the pinned rule is within 0.25 %/yr of the best of them. Among the 130
standard ones it is 53%, which is to say there is nothing there we can claim.

**Test, 2021-01 to 2023-11.** On 29 November, before any test number existed, we wrote down what would be
run: the main baseline, the linear ranker and the pinned rule, each for standard and for loss-averse
investors, with the weights already trained and nothing refitted. One caveat is real: the test of section 9
was run first, on 2 December, and we had read it, so we knew these years were bad for stocks before we ran
ours on 3 December. The list was not changed. CE in % per year, mean of gamma = 3, 9, 18, 35; the year columns
are the baseline's CE in its own rows and the difference to it in the others:

@@T_PRIMARY@@

- **The development pattern held.** Positive and not significant for standard investors, significant for
  loss-averse ones, and for the most cautious loss-averse investor +7.6 [+2.2, +13.9].
- **It is the same mechanism as before.** The baseline again realized more variance than it forecast (last
  row of the table in section 10.3), the rule held less stock (last column), and it gained in 2022 and 2023
  and gave a little back in 2021, when stocks rose.
- **Investors it never saw.** Applied unchanged to gamma = 5 and gamma = 26, against the baseline built for
  those investors, the standard rule scores @@UNSEEN@@. On the development weeks above it was behind for gamma = 5
  and ahead for gamma = 26, so for the bolder of the two we would not read much into either number.
- **Nothing beat cash here either.** Cash scored @@CASH_TEST@@ over these weeks. The rule turns a loss of 7.3 into a loss
  of 4.8.

![The two registered rankers minus the main baseline, with 95% intervals, on the development and the test years](figures/fig7_rankers_differences.png)

![CE by investor for the baseline and the rankers: the shared development weeks and the test years](figures/fig9_rankers_by_investor.png)

### 10.5 Reading the two families together

On the test years the trained certified policy was ahead of its Markowitz opponent by +2.8 %/yr [+0.4, +5.4]
(seven investors, section 9.1) and the pinned rule ahead of ours by +2.5 [-1.3, +6.5] (four investors). The
two numbers are not on identical weeks or investors, so they should not be subtracted; putting both families
through one backtest on the test years is the first open item in section 13. The bars were also not quite
equal there: scored in our backtest, Markowitz + deep risk is @@OPP_TEST@@ above our main baseline on the test
weeks, where the two were level in development. But the reading is the same in both. Neither policy picked
better stocks. Both held less stock than Markowitz in years when the stock mixes lost money, the trained
certified policy through its exposure network and the pinned rule through its risk miss, and both gained most
for cautious investors.

What the rankers do not have is the guarantee of section 6.1. They correct a separate Markowitz portfolio for
each investor, so nothing stops a cautious investor from holding more of some stock than a bolder one. We did
not measure it, and there is no reason to expect them to do better than the Markowitz rows of section 8.4.
The fair summary is that the rankers show, across many more architectures than the certified policy tried,
that the result does not depend on the network, and the certified policy shows how to get the same gain with
a property the rankers lack.
