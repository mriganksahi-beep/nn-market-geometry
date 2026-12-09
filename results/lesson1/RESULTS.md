# Lesson 1 results: MLP against ridge, NSE data

Run of commit `f15a484` on 9 December 2026 (Colab, CPU). Top 100 Nifty 500 members by traded value, daily 5-day IC over the test years 2016–2023, 1,974 days. Confidence intervals are circular block bootstrap (60-session blocks).

Note: the interaction-map caption in this run's figure has its colours reversed. In the figure, red marks a *lowered* score and blue a *raised* one (fixed in `nmg.probe` after this run).

## Predictive power

| Signal | Mean IC | 95% CI | Share of days positive |
|---|---|---|---|
| MLP (5 seeds) | 0.038 | 0.016 to 0.059 | 58% |
| Ridge | 0.035 | 0.012 to 0.059 | 57% |
| Momentum (12-1) | 0.026 | 0.004 to 0.049 | 56% |
| Low volatility | 0.029 | 0.006 to 0.052 | 53% |
| 1-week reversal | 0.010 | −0.004 to 0.024 | 53% |
| 1-month reversal | 0.000 | −0.014 to 0.014 | 49% |
| Illiquidity | −0.018 | −0.033 to −0.003 | 46% |
| Blend of the four classic factors | 0.022 | 0.005 to 0.037 | 57% |

| Difference, identical days | Estimate | 95% CI |
|---|---|---|
| MLP − ridge | +0.003 | −0.002 to +0.008 |
| MLP − momentum | +0.012 | −0.005 to +0.028 |
| MLP − blend | +0.016 | +0.001 to +0.031 |
| Ridge − blend | +0.014 | −0.003 to +0.030 |
| MLP − ridge, training from 2014 | +0.005 | −0.001 to +0.010 |

| Year | MLP | Ridge | Momentum | 1-week reversal | Blend |
|---|---|---|---|---|---|
| 2016 | 0.011 | 0.004 | −0.008 | 0.002 | −0.009 |
| 2017 | 0.013 | 0.019 | 0.049 | 0.015 | 0.029 |
| 2018 | 0.073 | 0.084 | 0.032 | −0.002 | 0.031 |
| 2019 | 0.077 | 0.072 | 0.078 | −0.029 | 0.058 |
| 2020 | 0.008 | 0.012 | −0.010 | 0.017 | −0.006 |
| 2021 | 0.030 | 0.027 | 0.039 | 0.007 | 0.032 |
| 2022 | 0.032 | 0.023 | −0.027 | 0.057 | −0.002 |
| 2023 | 0.060 | 0.042 | 0.059 | 0.013 | 0.041 |

## Expectations

| | Result |
|---|---|
| E1. MLP ≈ ridge | Holds: +0.003 (−0.002 to +0.008) |
| E2. Lower IC than the 500-stock paper | Holds, with a caveat: 0.035–0.038 here against 0.072 there, but the horizons differ (5 against 20 days) |
| E3. Overfitting visible | Holds: in 98% of models, training IC kept rising after validation IC peaked |
| E4. Responses monotone, close to ridge | Holds: the network's curves are monotone and either match ridge (momentum, weekly reversal) or are flatter (volatility, liquidity, 52-week high) |
| E6. A 2014 start keeps the sign of MLP − ridge | Holds: +0.005 (−0.001 to +0.010) |

## Reading

1. **The network adds nothing measurable over ridge.** As in the 500-stock paper, a model that can learn curves and interactions ranks no better than a straight-line model on the same ten features.
2. **Both are weakly better than the classic-factor blend.** The MLP's lead over the blend (+0.016) has a lower bound just above zero. It is one of four comparisons and should not be read as established.
3. **In large caps, the slow factors work at a one-week horizon and reversal does not.** Momentum and low volatility each have positive IC, while one-week and one-month reversal are indistinguishable from zero. Within the top 100, the less liquid names do *worse* (illiquidity IC −0.018), the opposite of the illiquidity premium.
4. **As in the paper, 2018–2019 carry a large share of the result.** Both models reach an IC above 0.07 in those years and are near zero in 2016, 2017 and 2020.
5. **The interactions the network learned are not yet evidence.** The maps show patterns, for example extra reversal among last week's winners in the most traded stocks, but they come from one year's models, and the network does not out-predict ridge. Under the project's rule (docs/PLAN.md), they are candidates to test for stability, not insights.
6. **Two lessons about method.** Validation IC is nearly flat across epochs, so the epoch early stopping keeps is close to arbitrary. The response and interaction probes also move one feature while holding correlated features (`illiq_60` and `adv_60`) fixed, which describes stocks that do not exist. Both are addressed in lesson 2.
