# Holdout results (NSE data): opened once

Commit `0dfb427`, run 2026-12-21 08:34, device cuda. First opened 2026-12-21 07:48 at commit 0dfb427, frozen rule #23 {"enter": 0.05, "keep": 0.5, "keep_extra": 0.2, "enter_mult": 0.5}; fingerprint ef1a021e, frozen spec 141021507b8a, code 7df15f94de83 (no resume).

Holdout: 717 sessions with five-day outcomes, 2024-01-01 to 2026-11-19. Hybrid epochs {2024: 20, 2025: 14, 2026: 15}.

## Verdict

```
F1  stack IC above zero                               +0.0530 [+0.0162, +0.0839]  (98.33%)  CONFIRMED
F2  stack − ridge-10 (IC)                             +0.0136 [+0.0010, +0.0259]  (98.33%)  CONFIRMED
F3  frozen band − reference, net excess a year        +0.0407 [-0.0090, +0.0981]  (98.33%)  not confirmed
S1  K2 − reference (hybrid), net excess a year        +0.0842 [+0.0094, +0.1529]  (95%, p 0.021)  not confirmed (Holm)
S2  wide (tuned) − hybrid (IC)                        -0.0001 [-0.0042, +0.0034]  (95%, p 0.948)  not confirmed
S3  frozen band net excess over the universe, a year  -0.0068 [-0.1003, +0.0816]  (95%, p 0.884)  not confirmed
S4  compression effect, both universes                +0.0033 [-0.0289, +0.0314]  (95%, p 0.832)  not confirmed
IC top 200: ridge-10 +0.0394, hybrid +0.0527, wide (tuned) +0.0525, attention-v2 +0.0520, stack +0.0530, K2 +0.0380
net excess a year: frozen band (stack) -0.0068, reference (stack) -0.0475, reference (hybrid) -0.0497, K2 (reference rule) +0.0345, frozen band (hybrid) -0.0145
```

Placebo (stack scores shuffled within each day): IC -0.0030 [-0.0086, +0.0026].

## Mean IC

| signal | ranks 101-200 | top 100 | top 200 |
|:-------------|----------------:|----------:|----------:|
| ridge-10 | 0.04 | 0.0386 | 0.0394 |
| hybrid | 0.0524 | 0.0511 | 0.0527 |
| wide (tuned) | 0.0524 | 0.051 | 0.0525 |
| attention-v2 | 0.0522 | 0.0497 | 0.052 |
| stack | 0.053 | 0.0511 | 0.053 |
| K2 | 0.046 | 0.0305 | 0.038 |

## IC by year (top 200)

| | ridge-10 | hybrid | wide (tuned) | attention-v2 | stack | K2 |
|-----:|-----------:|---------:|---------------:|---------------:|--------:|-------:|
| 2024 | 0.0425 | 0.0622 | 0.0628 | 0.0638 | 0.0638 | 0.0448 |
| 2025 | 0.046 | 0.0569 | 0.0565 | 0.0543 | 0.0566 | 0.0308 |
| 2026 | 0.0284 | 0.0369 | 0.0364 | 0.036 | 0.0367 | 0.0385 |

## Portfolios (annualised)

| portfolio | names | turnover | excess_gross | cost_long_only | excess_net | excess_net_lo | excess_net_hi | excess_net_sharpe_cohort |
|:---------------------|--------:|-----------:|---------------:|-----------------:|-------------:|----------------:|----------------:|---------------------------:|
| frozen band (stack) | 10 | 0.1093 | 0.028 | 0.0348 | -0.0068 | -0.1003 | 0.0816 | -0.0646 |
| reference (stack) | 20 | 0.3037 | 0.0516 | 0.0991 | -0.0475 | -0.1324 | 0.0278 | -0.5953 |
| reference (hybrid) | 20 | 0.318 | 0.0528 | 0.1025 | -0.0497 | -0.1353 | 0.0253 | -0.6016 |
| K2 (reference rule) | 20 | 0.0568 | 0.05 | 0.0156 | 0.0345 | -0.0635 | 0.1331 | 0.3534 |
| frozen band (hybrid) | 10 | 0.1067 | 0.0189 | 0.0334 | -0.0145 | -0.1113 | 0.0729 | -0.1399 |

## Net excess by year

| date | frozen band (stack) | reference (stack) | reference (hybrid) | K2 (reference rule) | frozen band (hybrid) |
|-------:|----------------------:|--------------------:|---------------------:|----------------------:|-----------------------:|
| 2024 | 0.0379 | -0.0237 | -0.0272 | 0.1582 | -0.0002 |
| 2025 | -0.0668 | -0.066 | -0.0819 | -0.0598 | -0.0451 |
| 2026 | 0.0108 | -0.0536 | -0.0387 | 0.001 | 0.0041 |

## Risk

| portfolio | max_drawdown | worst_year | worst_year_net_excess | positive_years | book_beta |
|:---------------------|---------------:|-------------:|------------------------:|:-----------------|------------:|
| frozen band (stack) | -0.1909 | 2025 | -0.066 | 2/3 | 0.7897 |
| reference (stack) | -0.2025 | 2025 | -0.0652 | 0/3 | 0.841 |
| reference (hybrid) | -0.2119 | 2025 | -0.081 | 0/3 | 0.8281 |
| K2 (reference rule) | -0.1502 | 2025 | -0.0591 | 2/3 | 0.9779 |
| frozen band (hybrid) | -0.1656 | 2025 | -0.0446 | 1/3 | 0.7579 |

Lesson 5's two reserved hypotheses (directed within-industry head; own-minus-industry input) were never built and were not run.
