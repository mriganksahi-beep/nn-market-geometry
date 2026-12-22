"""nn-market-geometry: neural networks for insight into the structure of Indian equity markets.

The data layer (prices, features, labels, point-in-time Nifty 500 membership, walk-forward
windows) comes from the sibling repository india-ml-vs-factors (package ``imvf``), so every
protection against look-ahead there carries over. This package adds:

    universe   the top-N liquid universe and a synthetic market with a planted signal
    tensors    packing a daily panel into days x stocks x features arrays
    metrics    daily Spearman IC (the yardstick) and the correlation loss (what networks minimise)
    models     the networks, one per lesson
    train      the training loop, ridge, and the walk-forward driver
    evaluate   IC summaries and day-by-day comparisons with block-bootstrap CIs
    probe      looking inside: response curves, interaction maps, neuron tables
"""

# Each notebook states the version it was written for; the setup cell stops if an older copy is open in Colab
# (the setup cell updates this package with git pull, but cannot update the notebook cells already open).
NOTEBOOK_VERSIONS = {"lesson4": "2026-12-11c", "lesson4b": "2026-12-11a", "lesson4c": "2026-12-14a", "lesson5": "2026-12-14a", "lesson5b": "2026-12-14a", "lesson6": "2026-12-14a", "lesson7": "2026-12-15a", "lesson8": "2026-12-15a", "lesson9": "2026-12-16a", "lesson10": "2026-12-17a", "final_freeze": "2026-12-18a", "final_holdout": "2026-12-18a", "live_weekly": "2026-12-22a"}
