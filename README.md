# Does trend following add return, or just remove risk?

The rule is one sentence: each month, hold an ETF if it returned more than cash over the past 12 months, otherwise hold cash. I test it on nine ETFs covering stocks, bonds, real estate, gold and commodities from March 2007 to November 2026, after costs. It returned 5.0% a year against 5.8% for holding all nine, with a worst loss of 8% against 32%. Compared with a buy-and-hold portfolio diluted with cash to the same market risk, it earned 1.5% a year more, but the t-statistic is 1.7, so 20 years of data cannot rule out luck. It helped in the slow declines of 2008 and 2022 and not at all in the fast one of March 2020.

## The rule

At the last close of each month, for each ETF, compare its total return over the past 12 months with the return on T-bills over the same 12 months.

- ETF return above T-bills: hold it for the next month.
- Otherwise: put that ninth of the portfolio in T-bills.

Each ETF gets an equal share of one ninth. There is no shorting and no borrowing.

The design was fixed before any results were computed. Twelve months is the standard lookback in the research on this effect (Moskowitz, Ooi and Pedersen, 2012), equal weights avoid having to estimate anything, and the nine ETFs are large, liquid funds that between them cover the main asset classes: SPY, EFA, EEM (stocks), VNQ (real estate), IEF, TLT, LQD (bonds), GLD (gold) and DBC (commodities).

Three details keep the backtest honest:

- **No look-ahead.** A signal computed at the end of March earns April's return. A test changes future prices and checks that no past result moves.
- **Costs.** Every dollar bought or sold pays 5 basis points. The rule turns over 1.5 times its value a year, so costs are 0.08% a year.
- **A fair benchmark.** Holding all nine, rebalanced monthly to equal weights and paying the same costs.

## Results

![Slightly less growth, a quarter of the worst loss](figures/growth.png)

| March 2007 to November 2026 | Trend rule | Hold all nine |
|---|---|---|
| Return per year | 5.0% | 5.8% |
| Volatility | 5.9% | 10.4% |
| Sharpe ratio | 0.60 | 0.45 |
| Worst drawdown | -8.1% | -31.5% |

T-bills returned 1.5% a year over the same period. The Sharpe ratio is the return above T-bills divided by its volatility, annualized by $\sqrt{12}$.

![The rule avoided the deep drawdowns](figures/drawdown.png)

## Is it timing, or just less risk?

The rule was 63% invested on average, so part of the smaller drawdown needs no skill: anyone can lose less by holding more cash. To separate the two I regress the rule's monthly excess return on the benchmark's:

$$r_t^{\text{trend}} - r_t^{f} = \alpha + \beta\,\left(r_t^{\text{hold}} - r_t^{f}\right) + \varepsilon_t .$$

$\beta$ is how much market risk the rule took. $\alpha$ is what it earned beyond that, which is the part that has to come from timing.

| $\alpha$ per year | t-statistic | $\beta$ | $R^2$ |
|---|---|---|---|
| 1.5% | 1.71 | 0.43 | 0.57 |

Another way to see it is to build the portfolio with that $\beta$: 43% in the nine ETFs and 57% in T-bills.

| | Trend rule | Hold all nine | Same-risk mix |
|---|---|---|---|
| Return per year | 5.0% | 5.8% | 3.5% |
| Worst drawdown | -8.1% | -31.5% | -14.2% |
| Nov 2007 to Feb 2009 | -1.5% | -29.8% | -12.5% |
| Feb to Mar 2020 | -4.5% | -10.7% | -4.6% |
| 2022 | -2.5% | -14.3% | -5.2% |

In 2008 and 2022 the rule beat the mix clearly. Those declines took months, long enough for a 12-month return to turn negative. March 2020 took five weeks. The rule was still invested and did no better than the mix.

**Is 1.5% a year real?** A t-statistic of 1.71 is below the usual 2. The estimate has a standard error of about 0.9% a year. If the true $\alpha$ is 1.5%, getting the t-statistic to 2 needs about $(2/1.71)^2 \times 20 \approx 27$ years of data, because a t-statistic grows with the square root of time. That is the honest position: the evidence points the right way and is not conclusive.

## Does it depend on the choices?

**On the period.** $\alpha$ is positive in all three, and not significant in any.

| | $\alpha$ per year | t-statistic | Sharpe, trend | Sharpe, hold |
|---|---|---|---|---|
| 2007 to 2012 | 2.8% | 1.3 | 0.75 | 0.51 |
| 2013 to 2019 | 0.5% | 0.5 | 0.52 | 0.53 |
| 2020 to 2026 | 1.3% | 0.9 | 0.52 | 0.38 |

From 2013 to 2019 there was no long decline to avoid, and the rule added nothing.

**On the lookback.** All four that I ran, over the same months:

| Lookback | Return per year | Sharpe | Worst drawdown | $\alpha$ per year | t-statistic |
|---|---|---|---|---|---|
| 3 months | 5.3% | 0.67 | -9.5% | 2.1% | 2.2 |
| 6 months | 5.1% | 0.65 | -6.9% | 1.9% | 2.1 |
| 9 months | 4.4% | 0.52 | -12.3% | 1.0% | 1.2 |
| 12 months | 5.0% | 0.60 | -8.1% | 1.5% | 1.7 |

It is good news that nothing breaks when the lookback changes. Three months has a t-statistic above 2, but I would be choosing it because it won, and the best of four tries needs a higher bar than one try does. The 12-month result is the one I report.

![The rule moves to cash in broad selloffs](figures/invested.png)

## What this does not show

- **Two events drive the drawdown result.** Twenty years sounds like a lot of data, but it contains two long declines.
- **The nine ETFs were picked today.** All of them survived and stayed liquid. A list drawn up in 2007 might have included some that did not.
- **Monthly data hides what happens within the month.** Drawdowns measured on daily prices would be deeper for both.
- **Taxes are ignored.** The rule sells much more often than buy-and-hold.

## Next step

Extend the test back before 2007 with index data for the same asset classes. More independent declines would do more to settle the question than any refinement of the rule.

## Reproduce

```
pip install -r requirements.txt
python -m pytest
python run.py
```

`strategy.py` has the rule, the backtest and the statistics. `run.py` downloads prices from Yahoo Finance, caches them in `data/`, and writes `results.json` and the figures.

## References

- Faber, M. T. (2007). A quantitative approach to tactical asset allocation. *Journal of Wealth Management* 9(4), 69-79.
- Moskowitz, T. J., Ooi, Y. H. and Pedersen, L. H. (2012). Time series momentum. *Journal of Financial Economics* 104(2), 228-250.
