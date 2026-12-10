# Lesson 2 results: training discipline, NSE data

> **Rerun with corrected code (10 December 2026, commit `71270b2`).** Two independent code reviews found that the first run's 2D interaction maps were wrong for correlated features and that Part B's test compared a difference with the uncertainty of a level. Parts B and E below are from the rerun with both fixed (and with the interaction strength bar raised from 0.10 to 0.15, set on synthetic data before the rerun). Parts A, C and D reproduced exactly. The first run's Part B and E numbers are kept at the end for the record.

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

Each of 40 networks trained with lesson 1's recipe was scored, at its first epoch and at the epoch early stopping kept, on the same 126 validation days, and the day-by-day difference was bootstrapped. The median gain early stopping claimed was **0.007**, and its paired 95% interval excluded zero in **3 of 40 networks (8%)** (E2 holds). Lesson 1's choice of epoch was, in almost every case, indistinguishable from stopping after one epoch.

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

## E. Interactions that recur (0 of 45)

| Pair | Leave-one-year-out correlation | Years agreeing | Strength (SD) |
|---|---|---|---|
| 12-month momentum × last week's return | 0.99 | 8 / 8 | 0.124 |
| 12-month momentum × 60-day volatility | 0.93 | 8 / 8 | 0.100 |
| 60-day volatility × position against 200-day average | 0.97 | 8 / 8 | 0.098 |
| largest one-day return × 200-day average | 0.98 | 8 / 8 | 0.077 |
| 12-month momentum × 200-day average | 0.89 | 8 / 8 | 0.072 |

![](E_top_interactions.png)

No pair passes the rule (recurrence and strength ≥ 0.15). Several have very consistent shapes across years, but all are small. The most consistent is momentum × last week's return: among long-term winners a down week raises the score and an up week lowers it, and among long-term losers the reverse. Under the first run's bar of 0.10 it would have passed, with momentum × volatility exactly at the bar; the bar was raised on synthetic data before this rerun, so the result stands as "none recur".

With the corrected maps, momentum × 200-day average falls from 0.132 to 0.072: as both reviewers predicted, its first-run strength was largely an artefact of the two features' correlation (0.65).

## What this does and does not show

The networks express a few consistent but small interactions; none is large enough to pass the pre-registered rule. The new recipe's lead over ridge, which cannot use interactions, is +0.006 with a confidence interval that includes zero. Lesson 2b tests directly whether interactions selected this way help ridge out of sample.

## First run, superseded (kept for the record)

Part B (unpaired test): median claimed gain 0.007 against a median standard error of a 126-day IC level of 0.030; no network exceeded two standard errors. Part E (incorrect maps, bar 0.10): three pairs recurred, momentum × 200-day average (0.132), momentum × last week's return (0.124) and momentum × volatility (0.112).
