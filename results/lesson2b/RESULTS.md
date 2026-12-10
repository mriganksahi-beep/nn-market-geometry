# Lesson 2b results: do the network's interactions predict? NSE data

> **Superseded (10 December 2026).** The interaction pairs tested here were selected with 2D interaction maps that two independent code reviews found to be wrong for correlated features. The test is rerun with corrected maps; this first run is kept as a record. Its comparison of ridge with and without lesson 2's original pairs (secondary result) did not depend on the maps' strength calculation for its inputs, but the selection did.

Run of commit `7945147` on 10 December 2026 (Colab, GPU). Top 100 Nifty 500 members by traded value, 5-day returns. For each test year 2018–2023, interactions were selected only from networks trained before that year (measured on the previous year's stocks) and given to ridge as products of centred ranks.

**Answer: no.** Ridge with the selected interactions ranks stocks exactly as well as ridge without them.

## Interactions selected without look-ahead

| Test year | Networks used | Pairs selected |
|---|---|---|
| 2018 | 2016–2018 | momentum × last week's return; volatility × 200-day average |
| 2019 | 2016–2019 | momentum × last week's return; volatility × 200-day average |
| 2020 | 2016–2020 | momentum × last week's return; volatility × 200-day average; momentum × volatility |
| 2021 | 2016–2021 | momentum × last week's return; volatility × 200-day average; momentum × volatility |
| 2022 | 2016–2022 | momentum × last week's return; momentum × volatility |
| 2023 | 2016–2023 | momentum × last week's return; momentum × volatility; volatility × 200-day average |

Momentum × last week's return was selected every year and ridge gave it a negative coefficient every year (−0.06 to −0.15), the same direction the networks learned. Volatility × 200-day average kept a positive sign. Momentum × volatility changed sign between years.

## Predictive power, 2018–2023 (1,479 days)

| Signal | Mean daily IC | 95% CI |
|---|---|---|
| Ridge + selected interactions | 0.043 | 0.013 to 0.071 |
| Ridge | 0.043 | 0.013 to 0.073 |
| Networks (5 per year) | 0.047 | 0.022 to 0.071 |

| Difference, identical days | Estimate | 95% CI |
|---|---|---|
| Ridge + interactions − ridge (primary) | −0.0003 | −0.004 to +0.004 |
| Networks − ridge | +0.004 | −0.005 to +0.013 |
| Ridge + lesson 2's three pairs − ridge, 2016–2023 (partly in-sample) | −0.001 | −0.004 to +0.001 |

## Expectations

| | Result |
|---|---|
| E1. Momentum × last week's return selected every year | Holds |
| E2. Every product term keeps its sign | Fails: momentum × volatility flips |
| E3. Gain between 0 and +0.006, CI includes zero | Fails on the point estimate (−0.0003); the CI does include zero, so the substance (no measurable gain) holds |

## Reading

The interactions the networks express every year carry no measurable information about future returns that ridge lacks. Even lesson 2's three pairs, chosen partly with hindsight, add nothing. The most stable of them (buy pullbacks in long-term winners) has a consistent direction but is too small to improve rankings out of sample.

Taken with lessons 1 and 2: for the 100 most liquid Indian stocks, ten features describing each stock on its own contain predictive information that a linear model already captures. A network's extra flexibility, whether used for curves or for interactions, finds nothing more. If neural networks are to add anything here, it must come from information a single stock's own features do not contain: its peers, its recent path, and its position relative to long-run anchors. That is what lessons 3–7 test.
