# Lesson 2b results: do the network's interactions predict? NSE data

Rerun of commit `f8933f0` on 10 December 2026 (Colab, CPU), with the corrected interaction maps and the 0.15 strength bar fixed before the run.

**Answer: the primary test could not be performed, and the secondary test says no.**

## Primary: interactions chosen year by year without look-ahead

For every test year from 2018 to 2023, the selection rule (recurrence across the networks trained before that year, and strength of at least 0.15 cross-sectional SD) selected **no interaction**. Ridge "with interactions" was therefore identical to plain ridge in every year, and the difference in IC is zero by construction (0.0000, interval [0, 0]). This is not evidence either way: there was nothing to test. The notebook's first version printed "no evidence that the interactions add predictive power" here; that wording was misleading and has been corrected to report "not tested".

Expectations E1 (momentum × last week's return selected every year) and E2 (selected terms keep their sign) fail only because nothing was selected; E3 holds trivially. None of the three is informative in this run.

| Daily 5-day IC, 2018–2023 (1,479 days) | Mean | 95% CI |
|---|---|---|
| Ridge (identical with and without interactions) | 0.043 | 0.013 to 0.073 |
| Networks (5 per year) | 0.047 | 0.022 to 0.071 |
| Networks − ridge | +0.004 | −0.005 to +0.012 |

## Secondary: lesson 2's original three interactions added to ridge (partly in-sample)

The three pairs that lesson 2's first run reported (momentum × 200-day average, momentum × last week's return, momentum × volatility), added to ridge as products of centred ranks for every test year 2016–2023:

| | Difference in daily IC | 95% CI |
|---|---|---|
| Ridge + the three pairs − ridge | −0.001 | −0.004 to +0.001 |

These pairs were chosen with networks trained up to 2022, which can only flatter them, and they include the most consistent interaction the networks express (momentum × last week's return, consistent in all 8 years). They still add nothing.

## Reading

Neural networks trained on ten features of each stock express a few very consistent but small interactions, none large enough to pass a rule fixed in advance. Given to a linear model, even the most consistent of them, selected with hindsight, does not improve out-of-sample ranking. Together with lessons 1 and 2: for India's 100 most liquid stocks, a straight line captures what these ten features know about next week's relative returns.

## First run, superseded (kept for the record)

The first run used interaction maps later found to be wrong for correlated features, and a strength bar of 0.10. It selected two or three pairs each year; ridge with them changed IC by −0.0003 (95% CI −0.004 to +0.004).

