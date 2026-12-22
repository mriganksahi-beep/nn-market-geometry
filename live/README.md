# Live paper trading

*Updated 22 December 2026 with data to 21 December 2026. 4 new week(s) recorded this run.*

The strategy tested on the 2024–2026 holdout in [the working paper](../README.md), and its three closest alternatives, trade on paper here week by week. Each week the models rank the 200 most traded Nifty 500 stocks using only what was known at that week's last close; each paper portfolio (a *book*) buys or sells at the next session's close and pays modelled trading costs. The *universe* below is the equal-weighted average of those 200 stocks. The record begins with the week ending 27 November 2026, the first week after the data used in the holdout test. Weeks that ended before the weekly updates began on 22 December 2026 were reconstructed on that day, with the frozen models and data up to each week's close only, and are marked below; from then on each week is recorded before its trades are executed. Every decision uses only data up to its week's close, and the log only ever grows: no decision is changed after it is recorded. Each update records a fingerprint of the log, and the commit history shows when every entry was published.

![Cumulative return over the universe](performance.png)

| Book | Since | Weeks | Return after costs | Universe | Over the universe | Weeks ahead | Worst relative fall | Costs paid |
|---|---|---|---|---|---|---|---|---|
| Frozen strategy: the stack, traded with the learned no-trade band | 2026-11-30 | 4 | -1.4% | -2.0% | **+0.6%** | 2/4 | -0.0% | 0.5% |
| The stack, traded with the simple buffer | 2026-11-30 | 4 | -1.1% | -2.0% | **+1.0%** | 2/4 | -0.3% | 0.8% |
| Cost-aware final layer (K2), traded with the simple buffer | 2026-11-30 | 4 | -1.3% | -2.0% | **+0.7%** | 2/4 | -0.2% | 0.2% |
| Benchmark idea: the ten-factor checklist, traded with the simple buffer | 2026-11-30 | 4 | -2.1% | -2.0% | **-0.0%** | 2/4 | +0.0% | 0.3% |

*Reconstructed: 4 week(s) (2026-11-27, 2026-12-04, 2026-12-11, 2026-12-18) ended before the weekly updates began and were recorded on 22 December 2026, after their trades would have been executed. They use the frozen models and data up to each week's close only, but they were not recorded in advance.*

**The questions the holdout left open**, answered week by week (difference in return after costs, annualised; the range is a 95% interval):

| Question | Weeks | Difference a year | Range |
|---|---|---|---|
| Does the learned no-trade band beat the simple buffer? (the holdout's F3) | 3 | -6.6% | too early (a range is shown from 8 weeks) |
| Does the cost-aware layer beat the simple buffer? (the holdout's S1) | 3 | -5.3% | too early (a range is shown from 8 weeks) |

A few weeks of results say almost nothing. The research's own estimate is that even three years give only about an even chance of telling a real trading edge of this size apart from luck, and that four years or more are needed for a firm answer. The point of this page is that the evidence accumulates honestly, week after week.

## Current books

**Frozen strategy: the stack, traded with the learned no-trade band** (decided at the close of 2026-12-18): FEDERALBNK, TITAN (new), INDHOTEL, PAYTM, ABCAPITAL, TVSMOTOR, AUROPHARMA, GRASIM, BAJAJ-AUTO, PNB

**The stack, traded with the simple buffer** (decided at the close of 2026-12-18): FEDERALBNK, TITAN, DIVISLAB, ADANIPOWER (new), DRREDDY, GMRAIRPORT (new), AXISBANK (new), INDHOTEL, PAYTM, ABCAPITAL, AUROPHARMA, GRASIM, SBIN, BAJAJ-AUTO, ADANIENT, POLYCAB, JSWSTEEL, JINDALSTEL, APOLLOHOSP, OIL

**Cost-aware final layer (K2), traded with the simple buffer** (decided at the close of 2026-12-18): DIVISLAB, LAURUSLABS, AUROPHARMA, FEDERALBNK, INDHOTEL, MCX, UNIONBANK, MOTHERSON, PNB, ICICIBANK, LENSKART, GROWW, PAYTM, ADANIPORTS, KOTAKBANK, APOLLOHOSP, MAHABANK, TVSMOTOR, COFORGE, ATHERENERG

**Benchmark idea: the ten-factor checklist, traded with the simple buffer** (decided at the close of 2026-12-18): TITAN, ADANIPORTS, GAIL, SBIN, FEDERALBNK, INDHOTEL, AUROPHARMA, ICICIBANK, TORNTPHARM, TVSMOTOR, DRREDDY, KOTAKBANK, JSWSTEEL, CIPLA, INDIANB, PNB, TATAPOWER, SUNPHARMA, NTPC, LT

## How it works

- **Books.** `frozen` is the specification tested on the 2024–2026 holdout: the stack of three networks, holding about ten stocks with a wide band to avoid needless trading. `stack-buffer` holds about twenty with the simple buffer; `k2` uses the final layer retrained on returns after costs; `checklist` is the classic ten-factor model, the benchmark idea.
- **Models.** Retrained once a year, on the first run of January, by exactly the recipe of the research, on data before that year's validation block.
- **Data.** Official NSE daily files, downloaded and adjusted each week by the [data layer](https://github.com/mriganksahi-beep/india-ml-vs-factors); the Nifty 500 membership is as of 30 November 2026, carried forward between the index's twice-yearly reviews.
- **Files.** `data/decisions.csv` (every weekly book, append-only), `data/performance.csv` (each holding period), `data/runs.csv` (each weekly update, with a fingerprint of the decision log).
