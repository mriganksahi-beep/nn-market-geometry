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
