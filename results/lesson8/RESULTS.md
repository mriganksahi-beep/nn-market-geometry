# Lesson 8 results (NSE data)

Commit `91c4526`, run 2026-12-15 13:44, device cpu.

## Verdict

```
S2  blend − hybrid   -0.0004 [-0.0055, +0.0040]  (98.75%)  not confirmed
IC top 200: ridge-10 +0.0457, gru-seq +0.0465, sig-ridge +0.0427, hybrid +0.0551, blend +0.0547
blend weights by year: 2016 0, 2017 0.5, 2018 0.5, 2019 0.5, 2020 0.25, 2021 0.5, 2022 0, 2023 0
```

## Mean IC

| signal | ranks 101-200 | top 100 | top 200 |
|:----------|----------------:|----------:|----------:|
| ridge-10 | 0.0525 | 0.0365 | 0.0457 |
| gru-seq | 0.052 | 0.04 | 0.0465 |
| sig-ridge | 0.047 | 0.0356 | 0.0427 |
| hybrid | 0.0626 | 0.046 | 0.0551 |
| blend | 0.0622 | 0.0454 | 0.0547 |

## Secondary (95%)

| universe | comparison | diff | ci_low | ci_high | days |
|:-----------|:---------------------|--------:|---------:|----------:|-------:|
| top 200 | sig-ridge − gru-seq | -0.0038 | -0.012 | 0.0043 | 1974 |
| top 200 | sig-ridge − ridge-10 | -0.003 | -0.0131 | 0.0071 | 1974 |

## By year (top 200)

| | ridge-10 | gru-seq | sig-ridge | hybrid | blend |
|-----:|-----------:|----------:|------------:|---------:|--------:|
| 2016 | 0.0295 | 0.0497 | 0.0517 | 0.0394 | 0.0394 |
| 2017 | 0.0314 | 0.0354 | 0.0338 | 0.0437 | 0.0431 |
| 2018 | 0.0805 | 0.0703 | 0.0623 | 0.0806 | 0.0831 |
| 2019 | 0.0934 | 0.0691 | 0.0842 | 0.0889 | 0.0938 |
| 2020 | 0.0264 | 0.0369 | 0.0337 | 0.0411 | 0.0435 |
| 2021 | 0.0307 | 0.028 | 0.0117 | 0.0459 | 0.0338 |
| 2022 | 0.0378 | 0.0581 | 0.0451 | 0.0564 | 0.0564 |
| 2023 | 0.0368 | 0.0241 | 0.0189 | 0.0449 | 0.0449 |

## How alike the rankings are

| | mean daily rank correlation |
|:----------------------|------------------------------:|
| sig-ridge vs gru-seq | 0.526 |
| sig-ridge vs ridge-10 | 0.557 |
| sig-ridge vs hybrid | 0.523 |
| gru-seq vs ridge-10 | 0.462 |

## Blend weights (chosen on validation blocks)

| test_year | ridge_penalty | weight | val_ic_w0.0 | val_ic_w0.25 | val_ic_w0.5 |
|------------:|----------------:|---------:|--------------:|---------------:|--------------:|
| 2016 | 22.0106 | 0 | 0.0405 | 0.0402 | 0.0389 |
| 2017 | 269.037 | 0.5 | 0.044 | 0.0524 | 0.0582 |
| 2018 | 31.8294 | 0.5 | 0.0599 | 0.0671 | 0.0702 |
| 2019 | 36700 | 0.5 | 0.0301 | 0.0323 | 0.0339 |
| 2020 | 41569.4 | 0.25 | 0.097 | 0.1013 | 0.1012 |
| 2021 | 4658.24 | 0.5 | 0.0165 | 0.0181 | 0.0183 |
| 2022 | 515168 | 0 | 0.0573 | 0.0497 | 0.0381 |
| 2023 | 56.4611 | 0 | 0.0573 | 0.0543 | 0.049 |

## The 15 terms with the largest own IC (and their ridge weights)

| term | own_ic | same_sign_years | ridge_weight | level | reading |
|:--------|---------:|------------------:|---------------:|--------:|:-----------------------------------------------------------------|
| r,r,t | -0.0355 | 8 | -0.0319 | 3 | third order: daily range → daily range → time |
| r,t | -0.0343 | 8 | -0.1987 | 2 | daily range: average level over the window (area under its path) |
| t,r,r | -0.0332 | 8 | -0.0216 | 3 | third order: time → daily range → daily range |
| r,t,t | -0.0328 | 7 | 0.1909 | 3 | third order: daily range → time → time |
| r ≡ r,r | -0.0256 | 7 | -0.0668 | 1 | daily range: latest level |
| r,r,r | -0.0256 | 7 | -0.0331 | 3 | third order: daily range → daily range → daily range |
| p,t,p | 0.0235 | 7 | 0.0335 | 3 | third order: price → time → price |
| p,t,t | 0.0231 | 8 | -0.0319 | 3 | third order: price → time → time |
| t,r,v | -0.0216 | 8 | -0.0467 | 3 | third order: time → daily range → volume |
| p,t | 0.0208 | 8 | 0.0976 | 2 | price: average level over the window (area under its path) |
| r,r,v | -0.018 | 8 | 0.037 | 3 | third order: daily range → daily range → volume |
| t,v,p | -0.0176 | 6 | -0.0013 | 3 | third order: time → volume → price |
| t,v,v | -0.0169 | 8 | 0.0174 | 3 | third order: time → volume → volume |
| v,r,r | -0.0156 | 8 | -0.0129 | 3 | third order: volume → daily range → daily range |
| t,r,p | -0.0155 | 7 | -0.0185 | 3 | third order: time → daily range → price |

## Share of total ridge weight by level

| level | ridge_weight |
|--------:|---------------:|
| 1 | 0.048 |
| 2 | 0.274 |
| 3 | 0.678 |
