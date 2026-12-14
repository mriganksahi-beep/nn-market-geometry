"""Lesson 5b: overseas markets as "speakers" for Indian stocks, plus the slower relationship inputs.

Why: India's market closes before Europe's and America's. News that moves US technology, global metals or crude
reaches Indian IT, metal or oil stocks with a delay. Each Indian session t here uses only global closes dated strictly
before t; trades enter at the close of t+1, so this is conservative and tests whether global moves keep spreading into
Indian prices over the following week.

For each stock and each series the *response* is the correlation, over the stock's last 250 sessions, of its return
relative to the universe with the series' move over the preceding night (its 1-session move). The series' *moves* are
its last 1-, 5- and 20-session changes, each scaled by its own trailing 250-session volatility at that horizon.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

SERIES = {
    "^GSPC": "S&P 500", "^IXIC": "Nasdaq", "^SOX": "US semiconductors", "^STOXX50E": "Euro Stoxx 50", "EEM": "emerging markets",
    "XLK": "US technology", "XLF": "US financials", "XLE": "US energy", "XLB": "US materials", "XLV": "US health care",
    "XLI": "US industrials", "XLY": "US consumer discretionary", "XLP": "US consumer staples", "XLU": "US utilities",
    "INFY": "Infosys ADR", "WIT": "Wipro ADR", "HDB": "HDFC Bank ADR", "IBN": "ICICI Bank ADR", "RDY": "Dr Reddy's ADR",
    "CL=F": "crude oil", "GC=F": "gold", "HG=F": "copper", "SI=F": "silver", "NG=F": "natural gas",
    "DBB": "base metals", "SLX": "steel", "DX-Y.NYB": "US dollar index", "^TNX": "US 10-year yield",
}
LEVEL_SERIES = {"^TNX"}                       # yields: changes in level, not log returns
WINDOW = 250


def fetch(cache_path: str, start: str = "2008-01-01") -> pd.DataFrame:
    """Daily adjusted closes (date x series) from Yahoo Finance, downloaded once and cached."""
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)
    import yfinance as yf
    raw = yf.download(list(SERIES), start=start, auto_adjust=True, progress=False, threads=True, ignore_tz=True)["Close"]
    raw = raw.reindex(columns=list(SERIES))
    missing = [s for s in SERIES if raw[s].notna().sum() < 1000]
    if missing:
        raise RuntimeError(f"Yahoo Finance returned too little data for {missing}; rerun the cell (downloads sometimes fail).")
    idx = pd.DatetimeIndex(raw.index)
    assert idx.tz is None, "dates must be exchange-local (a UTC index can shift a European close onto the previous day)"
    raw.index = idx.normalize()
    raw = raw[raw.index.dayofweek < 5]                                  # a weekend-dated bar could carry Monday's news
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    raw.to_parquet(cache_path)
    return raw


def synthetic(sessions: pd.DatetimeIndex, seed: int = 0) -> pd.DataFrame:
    """Random-walk global series on calendar days (for dry runs: no link to the synthetic Indian stocks)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(sessions.min() - pd.Timedelta(days=400), sessions.max() + pd.Timedelta(days=5))
    walk = np.exp(np.cumsum(rng.normal(0, 0.012, (len(days), len(SERIES))), axis=0)) * 100
    out = pd.DataFrame(walk, index=days, columns=list(SERIES))
    out["^TNX"] = 3 + np.cumsum(rng.normal(0, 0.05, len(days)))
    return out


def moves(raw: pd.DataFrame, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, np.ndarray]:
    """Per Indian session: each series' 1-session move (dated strictly before the session) and its scaled
    1-, 5-, 20-session moves (sessions x series x 3)."""
    raw = raw.sort_index()
    raw = raw.apply(lambda c: c if c.name in LEVEL_SERIES else c.where(c > 0))   # e.g. crude at -37.63 on 20 April 2020
    raw = raw.ffill()
    # last global close dated strictly before each Indian session
    pos = raw.index.searchsorted(sessions, side="left") - 1
    asof = np.array(raw.iloc[np.clip(pos, 0, None)].to_numpy(dtype=float), copy=True)
    asof[pos < 0] = np.nan
    level = pd.DataFrame(asof, index=sessions, columns=raw.columns)
    m1 = pd.DataFrame({c: (level[c].diff() if c in LEVEL_SERIES else np.log(level[c]).diff()) for c in raw.columns})
    m1 = m1.where(np.isfinite(m1))
    lim = 5 * m1.abs().rolling(WINDOW, min_periods=60).median() / 0.6745   # bad ticks and futures rolls: clip at ~5 sd
    m1 = m1.clip(-lim, lim)
    out = []
    for h in (1, 5, 20):
        mh = m1.rolling(h).sum()
        sd = mh.rolling(WINDOW, min_periods=120).std()
        out.append((mh / sd).clip(-4, 4))
    vals = np.stack([o.to_numpy() for o in out], axis=-1)
    return m1, np.nan_to_num(vals).astype("float32")


def relative_wide(prices: pd.DataFrame, panel: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily log returns (sessions x stocks) of the panel's stocks, minus each session's average over that day's universe."""
    p = prices[prices["stock_id"].isin(set(panel["stock_id"]))]
    w = np.log(p.pivot(index="date", columns="stock_id", values="adj_close")).diff().reindex(sessions)
    member = panel.assign(v=True).pivot(index="date", columns="stock_id", values="v").reindex(index=sessions, columns=w.columns)
    mean = w.where(member.notna()).mean(axis=1)
    return w.sub(mean, axis=0)


def _rolling_corr(x: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
    """x (T, N), y (T, G) with NaN as missing (set to 0) -> (T, N, G) correlation over the trailing ``window`` rows."""
    x, y = np.nan_to_num(x), np.nan_to_num(y)
    def csum(a):
        c = np.cumsum(a, axis=0)
        return np.concatenate([np.zeros((1,) + a.shape[1:]), c])
    def win(c):
        out = c[window:] - c[:-window]
        return np.concatenate([np.full((window - 1,) + out.shape[1:], np.nan), out])
    sx, sy = win(csum(x)), win(csum(y))
    sxx, syy = win(csum(x * x)), win(csum(y * y))
    sxy = win(csum(x[:, :, None] * y[:, None, :]))
    n = window
    cov = sxy - sx[:, :, None] * sy[:, None, :] / n
    vx, vy = sxx - sx ** 2 / n, syy - sy ** 2 / n
    with np.errstate(invalid="ignore", divide="ignore"):
        return cov / np.sqrt(vx[:, :, None] * vy[:, None, :])


def response(rel: pd.DataFrame, m1: pd.DataFrame) -> np.ndarray:
    """(sessions, stocks, series): correlation over the last 250 sessions of each stock's relative return with each
    series' preceding-night move (both known by the close of each session)."""
    r = np.nan_to_num(_rolling_corr(rel.to_numpy(), m1.to_numpy(), WINDOW)).astype("float32")
    assert np.isfinite(r).all()
    return r


def comovement(rel: pd.DataFrame, dd, panel: pd.DataFrame, window: int = WINDOW) -> np.ndarray:
    """(D, N, N) float16: correlation of the universe stocks' relative returns over the last ``window`` sessions,
    in the panel's (day, slot) order. Uses only sessions up to and including each day."""
    col = {s: i for i, s in enumerate(rel.columns)}
    R = np.nan_to_num(rel.to_numpy())
    sess_pos = rel.index.get_indexer(dd.sessions)
    assert (sess_pos >= 0).all(), "a panel session is missing from the returns"
    out = np.zeros((dd.D, dd.nmax, dd.nmax), np.float16)
    ids = dd.ids
    for d in range(dd.D):
        t = sess_pos[d]
        slots = np.flatnonzero(dd.exists[d])
        cols = np.array([col[s] for s in ids[d, slots]])
        X = R[max(0, t - window + 1):t + 1][:, cols]
        X = X - X.mean(0)
        X = X / (np.linalg.norm(X, axis=0) + 1e-12)
        out[d][np.ix_(slots, slots)] = (X.T @ X).astype(np.float16)
    return out


def to_slots(arr: np.ndarray, rel: pd.DataFrame, dd) -> np.ndarray:
    """(sessions, stocks, ...) in calendar/stock order -> (D, N, ...) in the panel's (day, slot) order."""
    col = {s: i for i, s in enumerate(rel.columns)}
    sess_pos = rel.index.get_indexer(dd.sessions)
    assert (sess_pos >= 0).all(), "a panel session is missing from the returns"
    out = np.zeros((dd.D, dd.nmax) + arr.shape[2:], arr.dtype)
    rows = sess_pos[dd.day]
    cols = np.array([col[s] for s in dd.ids[dd.day, dd.slot]])
    out[dd.day, dd.slot] = arr[rows, cols]
    return out
