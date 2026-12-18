# Lesson 10 results (NSE data)

Commit `e909fcf`, run 2026-12-18 07:01, device cpu.

T1 and K1: annualised net excess (0.01 = 1% a year). T2: annualised Sharpe ratio of net excess. T3: daily IC.

## Verdict

```
T1  blend 5+20 − hybrid (net excess, learned band)   -0.0047 [-0.0402, +0.0294]  (99.29%)  not confirmed
T2  neutralised − hybrid (Sharpe, learned band)      -0.0509 [-1.2872, +1.0789]  (99.29%)  not confirmed
T3  stack − hybrid (IC, top 200)                     +0.0043 [+0.0016, +0.0072]  (99.29%)  CONFIRMED
K1  learned band − reference (lesson 9)              +0.0598 [+0.0141, +0.1007]  (99.29%)  CONFIRMED
IC: hybrid +0.0551, 20-day +0.0528, blend 5+20 +0.0545, neutralised +0.0428, wide (tuned) +0.0578, attention-v2 +0.0587, stack +0.0593
net excess a year (learned band, 2017–2023): hybrid +0.0537, blend 5+20 +0.0489, neutralised +0.0445, stack +0.0703, reference (hybrid, 2017–2023) -0.0061
```

## IC (top 200, 2016–2023; last column against 20-day returns)

| signal | mean_ic | ci_low | ci_high | mean_ic_20day |
|:-------------|----------:|---------:|----------:|----------------:|
| hybrid | 0.0551 | 0.0384 | 0.072 | 0.0619 |
| 20-day | 0.0528 | 0.0337 | 0.0716 | 0.0614 |
| blend 5+20 | 0.0545 | 0.0366 | 0.0725 | 0.0624 |
| neutralised | 0.0428 | 0.0365 | 0.0496 | 0.0467 |
| wide (tuned) | 0.0578 | 0.0405 | 0.0754 | 0.0672 |
| attention-v2 | 0.0587 | 0.0436 | 0.0737 | 0.0679 |
| stack | 0.0593 | 0.0424 | 0.0761 | 0.0681 |

## How alike the signals are

| | mean daily rank correlation |
|:-----------------------------|------------------------------:|
| 20-day vs hybrid | 0.948 |
| neutralised vs hybrid | 0.764 |
| wide (tuned) vs hybrid | 0.93 |
| attention-v2 vs hybrid | 0.881 |
| wide (tuned) vs attention-v2 | 0.825 |

## Exposure of the score to each bet (mean daily correlation)

| | beta | size | \|PC2\| | \|PC3\| | \|PC4\| | \|PC5\| | \|PC6\| | R² on all |
|:------------|-------:|-------:|--------:|--------:|--------:|--------:|--------:|------------:|
| hybrid | -0.409 | 0.095 | 0.296 | 0.22 | 0.11 | 0.127 | 0.108 | 0.305 |
| neutralised | -0 | -0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Portfolios (learned band, 2017–2023, annualised)

| portfolio | names | turnover | excess_gross | cost_long_only | excess_net | excess_net_lo | excess_net_hi | sharpe_net |
|:------------------------------|--------:|-----------:|---------------:|-----------------:|-------------:|----------------:|----------------:|-------------:|
| hybrid (learned band) | 10 | 0.1198 | 0.0914 | 0.0378 | 0.0537 | -0.0288 | 0.1394 | 0.4524 |
| blend 5+20 (learned band) | 11.436 | 0.083 | 0.0756 | 0.0266 | 0.0489 | -0.0372 | 0.136 | 0.4242 |
| neutralised (learned band) | 11.436 | 0.1603 | 0.0985 | 0.054 | 0.0445 | -0.0334 | 0.1187 | 0.4015 |
| stack (learned band) | 10 | 0.11 | 0.1054 | 0.0352 | 0.0703 | -0.0152 | 0.1586 | 0.5915 |
| reference (hybrid, 2017–2023) | 19.997 | 0.2875 | 0.0844 | 0.0906 | -0.0061 | -0.0863 | 0.0744 | -0.0602 |

## Net excess by year

| date | hybrid | blend 5+20 | neutralised | stack |
|-------:|---------:|-------------:|--------------:|--------:|
| 2017 | -0.0022 | -0.0112 | 0.0535 | -0.0002 |
| 2018 | 0.133 | 0.2306 | -0.1207 | 0.1725 |
| 2019 | 0.1643 | 0.1186 | 0.0646 | 0.1843 |
| 2020 | -0.0531 | -0.0985 | -0.1703 | -0.0037 |
| 2021 | 0.1004 | 0.1037 | 0.228 | 0.1536 |
| 2022 | 0.0328 | 0.0218 | 0.1658 | 0.0054 |
| 2023 | 0.0027 | -0.02 | 0.0943 | -0.0194 |

## T1: re-aimed layers

| test_year | steps_kept | val_ic20_unchanged | val_ic20_best |
|------------:|-------------:|---------------------:|----------------:|
| 2016 | 18 | 0.0181 | 0.0216 |
| 2017 | 36 | 0.0676 | 0.0845 |
| 2018 | 204 | 0.0814 | 0.094 |
| 2019 | 0 | 0.0405 | 0.0405 |
| 2020 | 156 | 0.1489 | 0.1609 |
| 2021 | 0 | -0.0477 | -0.0477 |
| 2022 | 232 | 0.0345 | 0.0604 |
| 2023 | 0 | 0.0348 | 0.0348 |

(The rules chosen each year are in the Drive copy of this file and in `band_choices.csv`.)
