# Live paper trading

*Not started yet. The first weekly run of [`live_weekly`](../notebooks/live_weekly.ipynb) will record its first decisions here.*

The strategy tested on the 2024–2026 holdout and its three closest alternatives (a simpler version of it, the cost-aware network, and the classic ten-factor checklist as a benchmark) will trade on paper here, week by week, from the first run. Each week the models rank the 200 most traded Nifty 500 stocks using only what was known at that week's last close; each paper portfolio trades at the next session's close and pays modelled costs. The log only ever grows; each run records a fingerprint of it, and the commit history shows when every entry was published.
