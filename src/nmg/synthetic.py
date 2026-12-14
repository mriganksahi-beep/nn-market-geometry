"""Synthetic markets for checks that need an effect other lessons' generators do not plant.

``make_sector_momentum``: stocks belong to sectors; each day a stock's return is beta x market + its sector's
shock + its own noise, plus a planted drift proportional to its sector's average shock over the last five
sessions. A stock's own bars show its sector's recent move only through its own (larger) noise, so averaging
over the other stocks in its sector reveals the drift much better: information from other stocks helps.
Kept outside ``universe`` so that the code lesson 4's saved models were fingerprinted on stays unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_sector_momentum(n_stocks: int = 120, n_sectors: int = 8, start: str = "2010-01-01", end: str = "2014-12-31",
                         seed: int = 0, plant: float = 0.4, sector_vol: float = 0.008, ivol_range=(0.015, 0.025)):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    T, N = len(dates), n_stocks
    sector = np.arange(N) % n_sectors
    level = rng.uniform(16, 22, N)
    beta = rng.uniform(0.7, 1.3, N)
    ivol = rng.uniform(*ivol_range, N)
    mkt = rng.normal(0.0003, 0.010, T)
    shock = rng.normal(0, sector_vol, (T, n_sectors))
    r = np.zeros((T, N))
    for t in range(T):
        drift = plant * shock[max(0, t - 5):t].mean(axis=0)[sector] if t > 0 else 0.0
        r[t] = beta * mkt[t] + shock[t, sector] + drift + rng.normal(0, ivol)
    close = 100 * np.cumprod(1 + r, axis=0)
    prev = np.vstack([np.full(N, 100.0), close[:-1]])
    open_ = prev * np.exp(rng.normal(0, 0.003, (T, N)))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.006, (T, N))))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.006, (T, N))))
    tv = np.exp(level + 0.3 * rng.standard_normal((T, N)))
    ids = [f"S{i:03d}" for i in range(N)]
    prices = pd.DataFrame({"date": np.repeat(dates, N), "stock_id": np.tile(ids, T), "adj_close": close.ravel(),
                           "ret": r.ravel(), "turnover_inr": tv.ravel(), "open": open_.ravel(), "high": high.ravel(),
                           "low": low.ravel(), "close": close.ravel(), "volume": (tv / ((high + low + close) / 3)).ravel()})
    spells = pd.DataFrame({"stock_id": ids, "start": pd.Timestamp(start), "end": pd.NaT})
    return prices, spells, pd.Series([f"Sector{s}" for s in sector], index=ids, name="industry")


def make_news_spread(n_stocks: int = 120, n_sectors: int = 8, leaders: int = 3, start: str = "2010-01-01",
                     end: str = "2016-12-31", seed: int = 0, plant: float = 0.6):
    """News reaches a few lead stocks first and the rest of their sector over the following week.

    Each day every sector draws a news shock g. Its ``leaders`` most liquid stocks absorb it at once; every other
    stock in the sector drifts by ``plant`` x the average of its sector's last five shocks. A follower's own bars show
    the news only as it arrives; its leaders' recent returns show it in advance. ``plant=0`` is the null market
    (leaders still get news, nobody follows).
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    T, N = len(dates), n_stocks
    sector = np.arange(N) % n_sectors
    level = rng.uniform(16, 20, N)
    for s in range(n_sectors):                                          # the sector's first `leaders` stocks are most liquid
        level[np.flatnonzero(sector == s)[:leaders]] = rng.uniform(21, 22, leaders)
    lead = np.zeros(N, bool)
    for s in range(n_sectors):
        lead[np.flatnonzero(sector == s)[:leaders]] = True
    beta = rng.uniform(0.7, 1.3, N)
    ivol = rng.uniform(0.012, 0.020, N)
    mkt = rng.normal(0.0003, 0.010, T)
    common = rng.normal(0, 0.008, (T, n_sectors))
    news = rng.normal(0, 0.020, (T, n_sectors))
    r = np.zeros((T, N))
    for t in range(T):
        drift = plant * news[max(0, t - 5):t].mean(axis=0)[sector] if t > 0 else 0.0
        r[t] = beta * mkt[t] + common[t, sector] + np.where(lead, news[t, sector], drift) + rng.normal(0, ivol)
    close = 100 * np.cumprod(1 + r, axis=0)
    prev = np.vstack([np.full(N, 100.0), close[:-1]])
    open_ = prev * np.exp(rng.normal(0, 0.003, (T, N)))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.006, (T, N))))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.006, (T, N))))
    tv = np.exp(level + 0.3 * rng.standard_normal((T, N)))
    ids = [f"S{i:03d}" for i in range(N)]
    prices = pd.DataFrame({"date": np.repeat(dates, N), "stock_id": np.tile(ids, T), "adj_close": close.ravel(),
                           "ret": r.ravel(), "turnover_inr": tv.ravel(), "open": open_.ravel(), "high": high.ravel(),
                           "low": low.ravel(), "close": close.ravel(), "volume": (tv / ((high + low + close) / 3)).ravel()})
    spells = pd.DataFrame({"stock_id": ids, "start": pd.Timestamp(start), "end": pd.NaT})
    return prices, spells, pd.Series([f"Sector{s}" for s in sector], index=ids, name="industry")
