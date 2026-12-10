# Lesson 2 results: training discipline, NSE data

> **Superseded in part (10 December 2026).** Two independent code reviews found that the 2D interaction maps used in Part E were wrong when the two features are correlated, and that Part B compared a difference between epochs with the uncertainty of a level. Parts A, C and D are unaffected; the IC results are unaffected. Part E (which interactions recur) and Part B's statistic are superseded by the rerun with the corrected code. Kept here as the record of the first run.

Run of commit `67aa0f1` on 10 December 2026 (Colab, GPU). Top 100 Nifty 500 members by traded value, 5-day returns, test years 2016–2023 (1,974 days). All six pre-registered expectations held, and the pre-registered decision rule adopts the new training recipe for lessons 3–7.

## A. Overfitting on purpose (model for 2019, validation block only)

| Setting | Training IC, epoch 40 | Validation IC, epoch 40 | Gap |
|---|---|---|---|
| No brakes (64 neurons, no dropout, no weight decay) | 0.165 | 0.031 | 0.134 |
| Lesson 1 (32, dropout 0.2, weight decay 1e-3) | 0.099 | 0.015 | 0.084 |
| Heavy brakes (32, dropout 0.5, weight decay 1e-2) | 0.075 | 0.020 | 0.055 |

The gap shrinks as the brakes tighten (E1). Validation IC itself does not order the settings: at the noise level measured in Part B, differences of 0.015 between settings mean nothing.

![](A_overfitting.png)

## B. Early stopping against noise

Over 40 networks trained with lesson 1's recipe, the median gain early stopping claimed (best validation IC minus validation IC after the first epoch) was **0.007**. The median standard error of a 126-day mean IC, by block bootstrap, was **0.030**. No network's claimed gain exceeded two standard errors (E2). Lesson 1's choice of epoch was indistinguishable from chance.

The standard error is twice the 0.015 guessed in the lesson notes: overlapping 5-day returns make neighbouring days' ICs alike, so 126 days carry much less independent information than their number suggests.

## C. The new recipe

Epochs chosen on three inner validation blocks × two seeds:

| Test year | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 |
|---|---|---|---|---|---|---|---|---|
| Epochs | 4 | 4 | 26 | 23 | 23 | 21 | 28 | 28 |

![](C_epoch_choice.png)

The averaged curves are nearly flat: the number of epochs barely matters, so the choice matters little. The six curves for any year differ mainly in *level*, by block (the same network scores −0.02 on one half-year and +0.07 on another), not in shape. Several choices sit near the 30-epoch ceiling of the search, and the 2023 curve is still rising slowly at 30.

| Daily 5-day IC, 2016–2023 | Mean | 95% CI | Share of days positive |
|---|---|---|---|
| New recipe (20 networks, fixed epochs) | 0.041 | 0.021 to 0.061 | 60% |
| Lesson 1 recipe (5 networks, early stopping) | 0.038 | 0.016 to 0.060 | 58% |
| Ridge | 0.035 | 0.012 to 0.059 | 57% |

| Difference, identical days | Estimate | 95% CI |
|---|---|---|
| New recipe − lesson 1 recipe | +0.003 | −0.003 to +0.009 |
| New recipe − ridge | +0.006 | −0.002 to +0.013 |
| Lesson 1 recipe − ridge | +0.003 | −0.002 to +0.008 |

| Networks per ensemble | Agreement between two disjoint ensembles | Test IC (mean of 20 draws) | Spread of test IC across draws |
|---|---|---|---|
| 1 | 0.87 | 0.038 | 0.0020 |
| 2 | 0.93 | 0.040 | 0.0010 |
| 5 | 0.97 | 0.041 | 0.0009 |
| 10 | 0.99 | 0.041 | 0.0005 |

The recipe changes IC by an amount inside its uncertainty (E3), so it is adopted. Ensembling does what it should: two independent groups of ten networks rank stocks almost identically (0.99), against 0.87 for two single networks (E4). IC rises only slightly with ensemble size.

## D. Honest probes

![](D_feature_correlation.png)

Illiquidity and traded value have a rank correlation of −0.91; momentum, the 200-day average and the 52-week high are also strongly related (0.59–0.79).

![](D_ale_vs_median_probe.png)

ALE and lesson 1's median probe agree for momentum (gap 0.09) and weekly reversal (0.12) and disagree most for the largest one-day return of the past month (0.51) and for illiquidity (0.21) (E5). For the largest recent one-day return, the median probe says the stocks with the biggest jumps are scored *up*; ALE, on real stocks, says they are scored *down*. The median probe was asking about stocks with a huge one-day jump but median volatility, which barely exist (rank correlation 0.62). Under ALE, both illiquidity and traded value lower the score at the top of their ranges: holding one fixed while the other rises means higher volatility either way, and volatility is scored down.

## E. Interactions that recur (3 of 45)

| Pair | Leave-one-year-out correlation | Years agreeing | Strength (SD) |
|---|---|---|---|
| 12-month momentum × position against 200-day average | 0.88 | 8 / 8 | 0.13 |
| 12-month momentum × last week's return | 0.98 | 8 / 8 | 0.12 |
| 12-month momentum × 60-day volatility | 0.82 | 8 / 8 | 0.11 |
| *Nearest misses:* volatility × 200-day average | 0.72 | 8 / 8 | 0.10 (just below) |
| last week's return × traded value (lesson 1's candidate) | 0.97 | 8 / 8 | 0.06 |

![](E_top_interactions.png)

All three recurring interactions modify momentum (E6: fewer than five recur):

1. **Momentum × last week's return.** Among long-term winners, weekly reversal is strengthened: a winner that fell last week is scored up, one that jumped is scored down. Among long-term losers the pattern flips. In practitioners' terms: buy pullbacks in leaders, avoid chasing them after a pop.
2. **Momentum × volatility.** Momentum counts for more among low-volatility stocks and less among high-volatility ones, where high-volatility losers are scored up.
3. **Momentum × 200-day average.** A stock with strong 12-month momentum that now trades below its 200-day average is scored sharply down: momentum the price has already broken. Momentum and the 200-day position are correlated (0.65), so this combination is rare, and the strongest cell rests on comparatively few stocks.

Lesson 1's candidate (extra reversal among the most traded winners) recurs in shape but is too small to pass.

## What this does and does not show

These three patterns are stable features of how the networks rank stocks. They are not yet established as features of the market: the new recipe's lead over ridge, which cannot use interactions, is +0.006 with a confidence interval that includes zero. The test that would settle it is whether ridge with these three interactions added predicts better out of sample.
