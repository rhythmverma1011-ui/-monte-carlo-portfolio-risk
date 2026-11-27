# Monte Carlo Portfolio Risk Report

- Portfolio value: $1,000k | horizon: 10 trading days | simulations: 20,000 | confidence: 99%
- Data: synthetic sample (data/sample_prices.csv), 2016-01-04 to 2025-08-29
- Weights: US_Equity 35%, Intl_Equity 15%, EM_Equity 10%, US_Treasury 20%, Corp_Bond 10%, Gold 10%

## Horizon risk by model

| Model | Mean P&L | VaR 95 | ES 95 | VaR 99 | ES 99 | P(loss) | Median max DD |
|---|---|---|---|---|---|---|---|
| Normal | $3k | $43k | $55k | $62k | $71k | 46.9% | 2.2% |
| Student-t | $3k | $41k | $57k | $63k | $83k | 46.7% | 1.8% |
| Bootstrap | $3k | $42k | $59k | $70k | $84k | 45.9% | 1.8% |

Delta-normal (analytic) 99% VaR benchmark: $65k. 95% CI on the Normal-model 99% VaR from order statistics: $61k to $63k.

![fan](fan_chart.png)

![pnl](pnl_distribution.png)

## Where the tail risk comes from (component ES 99%, Student-t)

| Asset | Contribution | Share |
|---|---|---|
| US_Equity | $42k | 51% |
| Intl_Equity | $19k | 23% |
| EM_Equity | $15k | 18% |
| Gold | $5k | 5% |
| Corp_Bond | $3k | 4% |
| US_Treasury | $-782 | -1% |

## Out-of-sample backtest (1-day 99% VaR, rolling 500-day window)

| Model | Obs | Exceptions (exp.) | Kupiec p | Christoffersen p | Cond. cov. p | Last-250 exc. | Basel zone |
|---|---|---|---|---|---|---|---|
| Normal | 2019 | 32 (20.2) | 0.015 | 0.534 | 0.043 | 1 | green |
| Student-t | 2019 | 25 (20.2) | 0.300 | 0.428 | 0.427 | 1 | green |
| Bootstrap | 2019 | 24 (20.2) | 0.408 | 0.447 | 0.532 | 1 | green |

p < 0.05 rejects the model: Kupiec = wrong exception frequency, Christoffersen = exceptions cluster in time.

![bt_normal](backtest_normal.png)
![bt_student_t](backtest_student_t.png)
![bt_bootstrap](backtest_bootstrap.png)

## Stress tests (99%, 10-day)

| Scenario | VaR | ES |
|---|---|---|
| Base | $62k | $71k |
| Vol x2 | $119k | $136k |
| Correlation spike (>=0.8) | $70k | $81k |
| Crisis (vol x2.5 + corr spike + drift -40%/yr) | $175k | $198k |

Instantaneous hypothetical shocks (P&L):

| Shock | P&L |
|---|---|
| Equity crash | $-121k |
| Rates +200bp | $-75k |
| Stagflation | $-80k |

![stress](stress.png)
