# Lesson 3b results: is weekly reversal stronger when stocks move together? NSE data

Run of commit `abf841b` on 10 December 2026 (Colab, CPU). Universe: point-in-time Nifty 500 members ranked 101–200 by liquidity, disjoint from the top 100 on every day. Test years 2016–2023 (1,974 days). 95% intervals by circular block bootstrap over 60-day blocks.

**Verdict, by the rule fixed in advance: does not replicate.** The difference points the same way and is similar in size to what lesson 3 saw, but its interval includes zero.

## Primary test and robustness checks

| Test | IC, compressed days | IC, dispersed days | Difference (95% CI) |
|---|---|---|---|
| **Primary:** dislocation reversal, classified by this universe's compression | 0.030 | 0.014 | **+0.016 (−0.004 to +0.034)** |
| R1: classified by the top 100's compression | 0.031 | 0.011 | +0.020 (+0.002 to +0.039) |
| R2: excluding February–June 2020 | 0.026 | 0.016 | +0.009 (−0.008 to +0.027) |
| R5: own residual reversal instead of dislocation | 0.033 | 0.011 | +0.022 (−0.002 to +0.044) |

R3: the difference is positive in 7 of 8 years; the exception, 2019, is strongly negative (−0.074).

| Year | Compressed | Dispersed | Difference |
|---|---|---|---|
| 2016 | 0.030 | 0.004 | +0.026 |
| 2017 | 0.037 | 0.013 | +0.024 |
| 2018 | 0.015 | −0.023 | +0.038 |
| 2019 | −0.042 | 0.032 | −0.074 |
| 2020 | 0.058 | 0.004 | +0.054 |
| 2021 | 0.025 | 0.007 | +0.019 |
| 2022 | 0.048 | 0.038 | +0.010 |
| 2023 | 0.044 | 0.021 | +0.023 |

![](ic_by_compression_quintile.png)

By fifth of days from most dispersed to most compressed, mean IC is 0.003, 0.018, 0.016, 0.020, 0.043.

**R4: lesson 3's main finding replicates.** Reversing a stock's weekly move relative to its peers predicts next week's return in this universe too: IC +0.020 (+0.011 to +0.029), against +0.018 (+0.008 to +0.028) in the top 100.

## Reading

1. **Peer-relative weekly reversal is confirmed on independent stocks.** This is the project's first result established out of the sample in which it was found.
2. **The compression effect is suggestive, not confirmed.** It has the same direction and a similar size in a second group of stocks (+0.016 here against +0.020 in the top 100), it is positive in 7 of 8 years, and IC rises from the most dispersed fifth of days (0.003) to the most compressed (0.043). But by the pre-registered rule it does not replicate, and without February–June 2020 the difference halves (+0.009). Part of the pattern is one episode.
3. **R1 is not a rescue.** Classifying days by the top 100's compression gives an interval above zero, but the rule named the universe's own compression as the primary measure before the run, and choosing between measures afterwards would be exactly the selection the pre-registration exists to prevent.
4. **It is about reversal generally, not peers specifically.** The stock's own residual reversal shows a similar compressed-minus-dispersed difference (+0.022), so compression seems to strengthen weekly reversal as such.
5. **The test had limited power for an effect this size.** Its interval half-width is about 0.019, slightly larger than the effect observed in either universe. A decisive test needs more independent data: the sealed 2024–2026 holdout, opened once at the end of the project, is the natural place, with both universes and the rule written now.
