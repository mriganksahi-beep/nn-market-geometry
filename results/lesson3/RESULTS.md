# Lesson 3 results: stocks as points on a sphere, NSE data

Run of commit `a003263` on 10 December 2026 (Colab, CPU), after an independent review of the geometry code. Top 100 Nifty 500 members by traded value; 5-day returns entered at the close of t+1; ICs over the test years 2016–2023 (1,974 days); 95% block-bootstrap intervals.

## Verdicts

| | Question | Result | Verdict |
|---|---|---|---|
| **P1** | Does the geometry add information beyond the ten features? (ridge with six geometry inputs − ridge) | +0.002 (−0.004 to +0.007) | No evidence. Gains above about 0.007 IC are ruled out |
| **P2** | Does dislocation revert more when a stock's neighbourhood is stable? (least − most migrating third) | −0.009 (−0.027 to +0.010) | No evidence; the point estimate has the opposite sign |
| S1 | Do peers beat the stock's own reversal? (same stocks each day) | +0.003 (−0.004 to +0.010) | Not distinguishable |
| S2 | Do stocks catch up with their peers? (IC of peer move) | +0.005 (−0.011 to +0.023) | No |
| S3 | 3-year minus 3-month anchor (same stocks) | +0.001 (−0.003 to +0.005) | Anchors do not matter |
| S4 | Dislocation reversal on compressed vs dispersed days | +0.029 (+0.014 to +0.045) vs +0.009 (−0.004 to +0.021) | Descriptive: reversal concentrated in compressed markets |

## Single signals (daily 5-day IC, 2016–2023)

| Signal | Mean IC | 95% CI | Days positive |
|---|---|---|---|
| Own raw weekly reversal (−rev_1w) | 0.010 | −0.004 to +0.024 | 53% |
| Own residual reversal (−z5: market removed, volatility-scaled) | 0.015 | +0.001 to +0.029 | 54% |
| Dislocation reversal, 3-month peers | 0.016 | +0.007 to +0.026 | 54% |
| Dislocation reversal, 1-year peers | 0.018 | +0.008 to +0.028 | 56% |
| Dislocation reversal, 2-year peers | 0.018 | +0.009 to +0.028 | 56% |
| Dislocation reversal, 3-year peers | 0.017 | +0.008 to +0.027 | 56% |
| Peer move, 1-year peers | 0.005 | −0.011 to +0.023 | 51% |

| Year | Ridge + geometry | Ridge | Dislocation reversal (1y) | Own residual reversal | Peer move (1y) |
|---|---|---|---|---|---|
| 2016 | 0.007 | 0.004 | 0.012 | 0.008 | 0.012 |
| 2017 | 0.030 | 0.019 | 0.029 | 0.022 | 0.006 |
| 2018 | 0.074 | 0.084 | −0.002 | −0.014 | 0.032 |
| 2019 | 0.078 | 0.072 | 0.003 | −0.016 | 0.047 |
| 2020 | 0.025 | 0.012 | 0.033 | 0.033 | −0.007 |
| 2021 | 0.030 | 0.027 | 0.010 | 0.011 | 0.004 |
| 2022 | 0.020 | 0.023 | 0.048 | 0.062 | −0.039 |
| 2023 | 0.034 | 0.042 | 0.009 | 0.013 | −0.011 |

Ridge's coefficient on compression × dislocation was negative in every one of the eight test years (−0.009 to −0.037): in each year's training data, reversal was stronger when stocks moved together.

## Lens (descriptive; NSE industry labels are today's and used only to name things)

**Peers recover industries.** A stock's 15 one-year correlation peers share its industry 26–37% of the time across year-ends, against 9–10% by chance (median ratio 3.3, expected at least 2). The geometry is never told any industry.

**Only the market factor is stable.** The first principal component explains 19–41% of variance and is nearly identical from year to year (subspace overlap 0.88–0.98). Components 2–5 explain 2–6% each and change substantially from year to year (overlap 0.41–0.85). This supports using principal components as a lens rather than removing them. The market factor's share peaks in 2020 (0.41) and 2022 (0.36) and is lowest in 2017 and 2023 (0.19).

![](lens_market_map.png)

**The map.** Clusters match recognisable groups: public-sector banks (SBI, Canara, PNB, Bank of Baroda) apart from private banks; IT services (TCS, Infosys, Wipro, HCL, Tech Mahindra, and in 2023 Persistent and Coforge); metals; pharmaceuticals (2016). In 2023, the Adani group (Adani Enterprises, Green, Power, Energy Solutions, Total Gas, Wilmar, Ambuja, ACC) forms its own cluster across industries, after the events of early 2023.

![](lens_compression.png)

**Compression** peaks in March 2020 (average correlation 0.54) and again in 2022 (0.48), and is lowest in mid-2023 (0.11).

**Largest migrations** (full table in the run's `lens_migrations.csv`). Some are recognisable: Yes Bank in 2021 (three-year peers PNB, Bank of Baroda, Canara after its 2020 reconstruction); Reliance in 2021 (three-year peers HDFC Life, Hindustan Unilever, TCS, after the 2020 Jio and retail stake sales); Tata Elxsi in 2022 leaving its IT peers. Migration is noisy, though: on synthetic data with a fixed structure its average was about 0.5, so the top values here (0.84–0.91) need judgement before being read as re-ratings.

## Reading

1. **Rung 1 is a null.** Hand-built geometry does not add measurable information to the ten features; gains above about 0.007 IC are ruled out. The core idea in its simplest form (P2) is not supported.
2. **But a weekly reversal effect does exist in Indian large caps once the market is removed.** The stock's own raw weekly reversal is not distinguishable from zero (0.010), while reversal of the market-residual move (0.015) and of the move relative to peers (0.016–0.018) are positive with intervals that exclude zero. Peers do not clearly beat the residual move (S1), and ridge already captures most of this through its own reversal features (P1).
3. **The reversal is concentrated in compressed markets** (S4: 0.029 against 0.009), and ridge learned the same direction in every training window. This is consistent with research linking reversal profits to the returns from supplying liquidity, which are highest when markets are stressed. It was a descriptive question here and is now a hypothesis: to test it fairly it needs data it has not been seen on (a different universe, or the sealed holdout).
4. **Reversal and momentum work in different years.** Ridge (driven by momentum) is strongest in 2018–2019, when reversal is zero or negative; reversal is strongest in 2020 and 2022. A model that knew which regime it was in could combine them better than a fixed linear blend.
5. **The geometry is real as a description.** Peers recover industries at more than three times chance, the map shows sectors, ownership groups and the public/private bank split, and the principal components confirm that only the market factor is stable.
