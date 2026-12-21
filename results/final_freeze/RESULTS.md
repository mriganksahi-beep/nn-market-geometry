# Freeze (NSE data, development 2016–2023 only)

Commit `a3876e0`, run 2026-12-21 05:43.

## Frozen trading rule for the holdout

Rule #23: {"enter": 0.05, "keep": 0.5, "keep_extra": 0.2, "enter_mult": 0.5}

## Cost stress (2017–2023, 95%; net excess a year)

| costs | signal | band − reference diff | band − reference ci_low | band − reference ci_high | band_net_excess |
|:--------|:---------|------------------------:|--------------------------:|---------------------------:|------------------:|
| ×1 | hybrid | 0.0598 | 0.0276 | 0.0922 | 0.0537 |
| ×1 | stack | 0.0665 | 0.032 | 0.0979 | 0.0703 |
| ×1.5 | hybrid | 0.0863 | 0.0537 | 0.1191 | 0.035 |
| ×1.5 | stack | 0.1093 | 0.0711 | 0.1479 | 0.0665 |
| ×2 | hybrid | 0.1358 | 0.0988 | 0.1726 | 0.0394 |
| ×2 | stack | 0.1401 | 0.1019 | 0.1787 | 0.0506 |

## Without 2018 and 2019 (95%)

| check | diff | ci_low | ci_high | days |
|:---------------------------------------|-------:|---------:|----------:|-------:|
| K1 hybrid band − reference, net excess | 0.0692 | 0.0358 | 0.1041 | 1236 |
| stack band − reference, net excess | 0.0628 | 0.0226 | 0.1037 | 1236 |
| T3 stack − hybrid, IC | 0.0051 | 0.003 | 0.0073 | 1483 |
| stack IC | 0.0504 | 0.0329 | 0.0675 | 1483 |

## Risk (2017–2023)

| portfolio | max_drawdown | worst_year | worst_year_net_excess | positive_years | book_beta | net_excess |
|:-----------------------------------|---------------:|-------------:|------------------------:|:-----------------|------------:|-------------:|
| reference (hybrid) | -0.382 | 2020 | -0.1393 | 2/7 | 0.7697 | -0.0061 |
| learned band (hybrid) | -0.2901 | 2020 | -0.0531 | 5/7 | 0.7273 | 0.0537 |
| reference (stack) | -0.3627 | 2020 | -0.1329 | 3/7 | 0.7681 | 0.0038 |
| learned band (stack) | -0.2454 | 2023 | -0.0185 | 4/7 | 0.7319 | 0.0703 |
| frozen rule #23 (stack, in-sample) | -0.2413 | 2023 | -0.0123 | 5/7 | 0.7204 | 0.0871 |

Rough capacity: about ₹172 crore.

## Power over the holdout (~720 sessions)

| test | level | dev_effect | se_holdout | detectable_effect | power_if_dev_effect_holds | power_if_half_holds |
|:---------------------------------------|:--------|-------------:|-------------:|--------------------:|----------------------------:|----------------------:|
| F1 stack IC > 0 | 98.33% | 0.0593 | 0.014 | 0.0335 | 0.9681 | 0.3934 |
| F2 stack − ridge-10 IC | 98.33% | 0.0136 | 0.0058 | 0.0138 | 0.4859 | 0.1122 |
| F3 band − reference, net excess a year | 98.33% | 0.0665 | 0.0261 | 0.0626 | 0.5586 | 0.1307 |

## Deflated Sharpe ratio (trial-log rows on NSE data: 192)

| trials | spread | deflated_sharpe |
|---------:|:-------------------|------------------:|
| 50 | 72 rules | 0.307 |
| 50 | no-skill 1/sqrt(n) | 0.234 |
| 100 | 72 rules | 0.232 |
| 100 | no-skill 1/sqrt(n) | 0.164 |
| 192 | 72 rules | 0.176 |
| 192 | no-skill 1/sqrt(n) | 0.116 |
| 200 | 72 rules | 0.173 |
| 200 | no-skill 1/sqrt(n) | 0.113 |
