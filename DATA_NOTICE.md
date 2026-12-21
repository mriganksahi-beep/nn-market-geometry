# Data notice

This repository contains code, documents, summary results and the live paper-trading log. It contains no market data.

**Source.** All prices, volumes and index memberships used here are public data published by the National Stock Exchange of India (daily equity bhavcopy files and corporate-action lists) and by NSE Indices (press releases and constituent lists). They are downloaded, cleaned and adjusted by the companion repository [india-ml-vs-factors](https://github.com/mriganksahi-beep/india-ml-vs-factors), whose [data note](https://github.com/mriganksahi-beep/india-ml-vs-factors/blob/main/docs/DATA.md) describes every step and check. Anyone reproducing this work builds the data themselves from those public sources.

**Other sources.** Two lessons and the live models also use public series from Yahoo Finance, downloaded at run time and not redistributed: 28 overseas market series (indices, currencies, commodities and rates) for the attention model of lesson 5b, and the India and US volatility indices for lesson 6; their use is subject to Yahoo's terms. Industry labels come from NSE's published Nifty 500 constituent list, and the business groups in `reference/business_groups.csv` were compiled by hand from public company information (see `reference/README.md`).

**What is published here.** Results files report statistics computed from the data (rank correlations, portfolio returns, intervals). The live log (`live/data/`) records, for each week and each paper portfolio, the stock symbols held and their ranks; its performance file records portfolio-level returns. No price series are published.

**Paper trading only.** The live portfolios are hypothetical. No money is invested, no orders are placed, and nothing in this repository is investment advice or a recommendation to buy or sell any security.

**Accuracy.** The data are believed to be accurate but are not guaranteed. Known limitations (price returns without dividends, a membership list that must be refreshed after each index review, and modelled trading costs) are described in the README and the data note.
