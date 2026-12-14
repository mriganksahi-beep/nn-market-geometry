# Lesson 5b results (NSE data)

Commit `24c5fca`, run 2026-12-14 12:51, device cuda. Overseas data 2008-01-02..2026-12-14.

## Verdict

```
R1b  attention-v2 − twin-v2       +0.0039 [-0.0021, +0.0104]  (97.5%)  not confirmed
R2b  attention-v2 − hybrid        +0.0036 [-0.0029, +0.0101]  (97.5%)  not confirmed
R1b | industry-labelled stocks attention-v2 − twin-v2       +0.0026 [-0.0045, +0.0099]  (97.5%)  not confirmed
R1b | outside any listed group attention-v2 − twin-v2       +0.0042 [-0.0020, +0.0110]  (97.5%)  not confirmed
R1b is CONFIRMED only if its interval and both survivorship checks are above zero (see 'confirmed' above)
IC top 200: hybrid +0.0550, attention (lesson 5) +0.0572, twin-v2 +0.0547, attention-v2 +0.0587
```

## Mean IC

| signal               |   ranks 101-200 |   top 100 |   top 200 |
|:---------------------|----------------:|----------:|----------:|
| hybrid               |          0.0626 |    0.046  |    0.055  |
| attention (lesson 5) |          0.0652 |    0.0486 |    0.0572 |
| twin-v2              |          0.0631 |    0.0445 |    0.0547 |
| attention-v2         |          0.069  |    0.0475 |    0.0587 |

## Secondary (95%)

| comparison                          |   diff |   ci_low |   ci_high |   days | universe      |
|:------------------------------------|-------:|---------:|----------:|-------:|:--------------|
| attention-v2 − attention (lesson 5) | 0.0015 |  -0.0022 |    0.0054 |   1974 | nan           |
| attention-v2 − twin-v2              | 0.003  |  -0.0034 |    0.01   |   1974 | top 100       |
| attention-v2 − twin-v2              | 0.0058 |   0.0008 |    0.0111 |   1974 | ranks 101-200 |

## By year (top 200)

|      |   hybrid |   attention (lesson 5) |   twin-v2 |   attention-v2 |
|-----:|---------:|-----------------------:|----------:|---------------:|
| 2016 |   0.0394 |                 0.0554 |    0.0391 |         0.0532 |
| 2017 |   0.0437 |                 0.0393 |    0.0415 |         0.0465 |
| 2018 |   0.0806 |                 0.0796 |    0.0793 |         0.0761 |
| 2019 |   0.0889 |                 0.0784 |    0.0896 |         0.0817 |
| 2020 |   0.0411 |                 0.0459 |    0.0377 |         0.045  |
| 2021 |   0.0459 |                 0.0575 |    0.0449 |         0.0626 |
| 2022 |   0.0564 |                 0.0571 |    0.0548 |         0.0559 |
| 2023 |   0.0449 |                 0.0445 |    0.0516 |         0.0486 |

## IC lost when a head is silenced (IC on sampled days +0.0582)

|                     |   IC lost |
|:--------------------|----------:|
| silence co-movement |    0.0019 |
| silence lead-lag    |    0.0001 |
| silence industry    |    0.0047 |
| silence group       |   -0.0001 |
| silence global      |   -0.0008 |

## Which overseas series each industry listens to

|                                   | top 3 overseas series (signed weight)                                             |
|:----------------------------------|:----------------------------------------------------------------------------------|
| no label                          | IBN (ICICI Bank ADR) +0.05, RDY (Dr Reddy's ADR) +0.03, SI=F (silver) +0.02       |
| Financial Services                | HDB (HDFC Bank ADR) +0.04, IBN (ICICI Bank ADR) +0.03, RDY (Dr Reddy's ADR) -0.01 |
| Capital Goods                     | DBB (base metals) -0.02, IBN (ICICI Bank ADR) +0.03, RDY (Dr Reddy's ADR) -0.03   |
| Construction Materials            | HDB (HDFC Bank ADR) -0.04, RDY (Dr Reddy's ADR) -0.05, XLE (US energy) -0.14      |
| Power                             | HDB (HDFC Bank ADR) -0.04, INFY (Infosys ADR) -0.07, RDY (Dr Reddy's ADR) -0.04   |
| Fast Moving Consumer Goods        | HDB (HDFC Bank ADR) -0.07, IBN (ICICI Bank ADR) -0.04, XLE (US energy) -0.13      |
| Chemicals                         | HDB (HDFC Bank ADR) -0.03, INFY (Infosys ADR) +0.02, SI=F (silver) -0.02          |
| Healthcare                        | HDB (HDFC Bank ADR) -0.10, IBN (ICICI Bank ADR) -0.06, XLE (US energy) -0.08      |
| Metals & Mining                   | DBB (base metals) +0.17, HG=F (copper) +0.10, SLX (steel) +0.13                   |
| Services                          | CL=F (crude oil) -0.02, HDB (HDFC Bank ADR) +0.03, XLE (US energy) -0.04          |
| Oil Gas & Consumable Fuels        | IBN (ICICI Bank ADR) -0.06, SI=F (silver) -0.05, XLE (US energy) +0.07            |
| Realty                            | HDB (HDFC Bank ADR) +0.06, IBN (ICICI Bank ADR) +0.06, RDY (Dr Reddy's ADR) +0.06 |
| Construction                      | HDB (HDFC Bank ADR) +0.04, IBN (ICICI Bank ADR) +0.05, SI=F (silver) -0.05        |
| Information Technology            | INFY (Infosys ADR) +0.09, WIT (Wipro ADR) +0.04, XLK (US technology) +0.05        |
| Automobile and Auto Components    | DBB (base metals) -0.03, GC=F (gold) -0.02, HDB (HDFC Bank ADR) -0.02             |
| Consumer Durables                 | DBB (base metals) -0.03, RDY (Dr Reddy's ADR) -0.03, XLE (US energy) -0.13        |
| Consumer Services                 | IBN (ICICI Bank ADR) +0.04, RDY (Dr Reddy's ADR) +0.03, XLE (US energy) -0.03     |
| Telecommunication                 | CL=F (crude oil) -0.03, IBN (ICICI Bank ADR) -0.04, XLI (US industrials) +0.03    |
| Diversified                       | IBN (ICICI Bank ADR) -0.10, RDY (Dr Reddy's ADR) -0.10, SI=F (silver) -0.19       |
| Textiles                          | HG=F (copper) -0.04, RDY (Dr Reddy's ADR) -0.06, XLB (US materials) -0.04         |
| Media Entertainment & Publication | CL=F (crude oil) +0.02, DBB (base metals) +0.03, IBN (ICICI Bank ADR) -0.04       |

Global report weights (last 1 / 5 / 20 sessions): [0.06300000101327896, 0.1469999998807907, -0.08500000089406967]

## By market regime

|          |   mean |   count |
|:---------|-------:|--------:|
| calm     | 0.0019 |     660 |
| middle   | 0.001  |     654 |
| stressed | 0.0089 |     660 |

## Portfolios (annualised)

| universe   | model                | buffer   |   turnover |   excess_gross |   excess_net |   excess_net_lo |   excess_net_hi |   spread_gross |   spread_net |   spread_net_lo |   spread_net_hi |
|:-----------|:---------------------|:---------|-----------:|---------------:|-------------:|----------------:|----------------:|---------------:|-------------:|----------------:|----------------:|
| top 200    | hybrid               | False    |     0.6663 |         0.0842 |      -0.1229 |         -0.1856 |         -0.0597 |         0.2766 |      -0.124  |         -0.3061 |          0.0591 |
| top 200    | hybrid               | True     |     0.2851 |         0.0802 |      -0.0089 |         -0.083  |          0.0625 |         0.264  |       0.1089 |         -0.1048 |          0.311  |
| top 200    | attention (lesson 5) | False    |     0.6939 |         0.1167 |      -0.1134 |         -0.1776 |         -0.0525 |         0.3136 |      -0.1114 |         -0.2805 |          0.0463 |
| top 200    | attention (lesson 5) | True     |     0.3367 |         0.115  |       0.0021 |         -0.0699 |          0.0692 |         0.2951 |       0.1084 |         -0.0947 |          0.2883 |
| top 200    | twin-v2              | False    |     0.6519 |         0.0922 |      -0.1086 |         -0.1798 |         -0.0393 |         0.2752 |      -0.1189 |         -0.3034 |          0.0646 |
| top 200    | twin-v2              | True     |     0.2743 |         0.08   |      -0.0058 |         -0.0787 |          0.0633 |         0.2481 |       0.0979 |         -0.118  |          0.2951 |
| top 200    | attention-v2         | False    |     0.695  |         0.1147 |      -0.1134 |         -0.1715 |         -0.0604 |         0.3232 |      -0.0984 |         -0.2693 |          0.0684 |
| top 200    | attention-v2         | True     |     0.3409 |         0.0997 |      -0.0135 |         -0.0778 |          0.0466 |         0.2995 |       0.1141 |         -0.0818 |          0.2932 |
| top 100    | hybrid               | False    |     0.6741 |         0.0646 |      -0.0794 |         -0.1535 |         -0.0061 |         0.2399 |      -0.0138 |         -0.2571 |          0.2242 |
| top 100    | hybrid               | True     |     0.2972 |         0.0696 |       0.0058 |         -0.0745 |          0.0807 |         0.2713 |       0.1744 |         -0.0948 |          0.4396 |
| top 100    | attention (lesson 5) | False    |     0.7093 |         0.0963 |      -0.0601 |         -0.1332 |          0.009  |         0.2955 |       0.0244 |         -0.1982 |          0.2369 |
| top 100    | attention (lesson 5) | True     |     0.348  |         0.1007 |       0.0239 |         -0.0534 |          0.0941 |         0.2891 |       0.1714 |         -0.0758 |          0.397  |
| top 100    | twin-v2              | False    |     0.6611 |         0.0714 |      -0.0699 |         -0.1474 |          0.0034 |         0.2386 |      -0.0125 |         -0.2531 |          0.2184 |
| top 100    | twin-v2              | True     |     0.2859 |         0.0756 |       0.0145 |         -0.0658 |          0.0903 |         0.2625 |       0.1679 |         -0.1011 |          0.4295 |
| top 100    | attention-v2         | False    |     0.7044 |         0.0856 |      -0.0685 |         -0.1313 |         -0.01   |         0.2788 |       0.0102 |         -0.2198 |          0.2262 |
| top 100    | attention-v2         | True     |     0.3494 |         0.0787 |       0.0018 |         -0.0642 |          0.0661 |         0.295  |       0.1746 |         -0.0583 |          0.4044 |
