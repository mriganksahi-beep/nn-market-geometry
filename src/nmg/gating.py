"""Lesson 6: market intelligence. A gate reads the market's state each day and decides how much to trust each expert.

Experts: frozen models whose test-period predictions are genuinely out of sample (ridge-10, gru-seq, attention-v2).
State: 12 numbers known at the close of the signal day (``STATE``), each standardised against its own trailing 500
sessions only. Gate: expert weights = softmax(A x state + b); score = weighted sum of the experts' daily z-scores.

The gate learns only from the experts' out-of-sample predictions: for each year it trains on all earlier test years
(six sessions purged before the year starts), so it never sees an expert's in-sample predictions.

Twin: the same gate given a constant state, so it learns one fixed blend. Placebo: the same gate in which every day gets
the state of a random earlier training day (at least 30 sessions back), which breaks the link between state and day
without ever using the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from nmg.metrics import daily_ic, ic_loss, zscore_days

PURGE = 6                     # a 5-day label starting at the close of t+1 is complete by the close of t+6
TRACK = (25, 6)               # track record: mean daily IC over signal days t-25 .. t-6
STD_WINDOW, STD_MIN = 500, 120


def vix_asof(raw: pd.DataFrame, sessions: pd.DatetimeIndex, max_age_days: int = 10) -> pd.DataFrame:
    """India VIX at the session's own close (dates <= t); US VIX from closes dated strictly before t. Fails if the latest
    available value is more than ``max_age_days`` calendar days old (a silent gap would freeze the state)."""
    out = {}
    for col, side in (("^INDIAVIX", "right"), ("^VIX", "left")):
        s = raw[col].dropna().sort_index()
        pos = s.index.searchsorted(sessions, side=side) - 1
        v = s.to_numpy()[np.clip(pos, 0, None)].astype(float)
        v[pos < 0] = np.nan
        age = (sessions - s.index[np.clip(pos, 0, None)]).days
        assert (age[pos >= 0] <= max_age_days).all(), f"{col} has a gap longer than {max_age_days} days"
        out[col] = v
    return pd.DataFrame(out, index=sessions)


def fetch_vix(cache_path: str, start: str = "2008-01-01") -> pd.DataFrame:
    import os
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)
    import yfinance as yf
    raw = yf.download(["^INDIAVIX", "^VIX"], start=start, auto_adjust=True, progress=False, ignore_tz=True)["Close"]
    idx = pd.DatetimeIndex(raw.index)
    assert idx.tz is None
    raw.index = idx.normalize()
    raw = raw[raw.index.dayofweek < 5]
    if raw.notna().sum().min() < 1000:
        raise RuntimeError("Yahoo Finance returned too little VIX data; rerun the cell.")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    raw.to_parquet(cache_path)
    return raw


def synthetic_vix(sessions: pd.DatetimeIndex, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(sessions.min() - pd.Timedelta(days=30), sessions.max() + pd.Timedelta(days=5))
    x = 18 + np.cumsum(rng.normal(0, 0.6, (len(days), 2)), axis=0) * 0.3
    return pd.DataFrame(np.clip(x, 9, 80), index=days, columns=["^INDIAVIX", "^VIX"])


def _standardise(df: pd.DataFrame) -> pd.DataFrame:
    mean = df.rolling(STD_WINDOW, min_periods=STD_MIN).mean()
    sd = df.rolling(STD_WINDOW, min_periods=STD_MIN).std()
    return ((df - mean) / sd).clip(-3, 3).fillna(0.0)


def track_record(dd, expert_scores: dict, days) -> pd.DataFrame:
    """Each expert's mean daily IC over signal days t-25 .. t-6 (outcomes complete by day t), for every session."""
    out = {}
    for name, s in expert_scores.items():
        ic = daily_ic(s, dd.Y, dd.labelled, dd.sessions, days=days).reindex(dd.sessions)
        lo, hi = TRACK
        out[f"track: {name}"] = ic.shift(hi).rolling(lo - hi + 1, min_periods=10).mean()
    return pd.DataFrame(out, index=dd.sessions)


def market_state(prices: pd.DataFrame, panel: pd.DataFrame, sessions: pd.DatetimeIndex, vix: pd.DataFrame,
                 dd, expert_scores: dict, expert_days) -> pd.DataFrame:
    """The 12 state variables on the panel's sessions (dd.sessions), each standardised against its own past only."""
    p = prices[prices["stock_id"].isin(set(panel["stock_id"]))]
    p = p.assign(adj_close=p["adj_close"].where(p["adj_close"] > 0))
    close = p.pivot(index="date", columns="stock_id", values="adj_close").reindex(sessions)
    value = p.pivot(index="date", columns="stock_id", values="turnover_inr").reindex(sessions)
    member = panel.assign(v=True).pivot(index="date", columns="stock_id", values="v").reindex(index=sessions, columns=close.columns).notna()
    r = np.log(close).diff()
    rm = r.where(member)
    mkt = rm.mean(axis=1)
    ma200 = close.rolling(200, min_periods=150).mean()
    raw = pd.DataFrame({
        "market 5d": mkt.rolling(5).sum(), "market 20d": mkt.rolling(20).sum(), "market 60d": mkt.rolling(60).sum(),
        "market volatility 20d": mkt.rolling(20).std(),
        "dispersion 20d": rm.std(axis=1).rolling(20).mean(),
        "breadth (above 200d avg)": (close > ma200).astype(float).where(member & ma200.notna()).mean(axis=1),
        "liquidity": np.log(value.where(member).sum(axis=1).replace(0, np.nan))
                     - np.log(value.where(member).sum(axis=1).replace(0, np.nan).rolling(250, min_periods=120).mean()),
    }, index=sessions)
    v = vix_asof(vix, sessions)
    raw["India VIX"], raw["US VIX"] = v["^INDIAVIX"], v["^VIX"]
    state = _standardise(raw.astype(float)).reindex(dd.sessions)
    tr = track_record(dd, expert_scores, expert_days)
    # a fixed scale (a 0.05 IC is one unit), not trailing standardisation: track records exist only from early 2016, and a
    # 120-session warm-up would switch them off for the first gate year
    state = pd.concat([state, (tr.astype(float) / 0.05).clip(-3, 3).fillna(0.0)], axis=1).astype(float)
    assert np.isfinite(state.to_numpy()).all()
    return state


class Gate(nn.Module):
    def __init__(self, n_state: int, n_experts: int, mode: str = "gate", seed: int = 0):
        super().__init__()
        self.mode = mode
        g = torch.Generator().manual_seed(seed)
        self.A = nn.Parameter(torch.randn(n_experts, n_state, generator=g) * 0.01)
        self.b = nn.Parameter(torch.zeros(n_experts))

    def weights(self, state: torch.Tensor) -> torch.Tensor:
        if self.mode == "twin":
            state = torch.zeros_like(state)
        return torch.softmax(state @ self.A.T + self.b, dim=-1)

    def forward(self, state: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        return (self.weights(state)[:, None, :] * Z).sum(-1)


def fit_gate(state: np.ndarray, Z: np.ndarray, Y: np.ndarray, M: np.ndarray, train: np.ndarray, mode: str, seed: int,
             lr: float = 1e-2, wd: float = 1e-2, max_steps: int = 400, every: int = 10, patience: int = 8, val: int = 126):
    """Full-batch training on ``train`` days (the last ``val`` of them for early stopping)."""
    tr, va = train[:-val], train[-val:]
    S, Zt, Yt, Mt = (torch.tensor(a) for a in (state, Z, Y, M))
    model = Gate(state.shape[1], Z.shape[-1], mode, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = -np.inf, {k: v.clone() for k, v in model.state_dict().items()}, 0
    with torch.no_grad():
        best = -ic_loss(model(S[va], Zt[va]), Yt[va], Mt[va]).item()                 # the equal blend is a candidate
    for step in range(1, max_steps + 1):
        opt.zero_grad()
        loss = ic_loss(model(S[tr], Zt[tr]), Yt[tr], Mt[tr])
        loss.backward()
        opt.step()
        if step % every == 0:
            with torch.no_grad():
                v = -ic_loss(model(S[va], Zt[va]), Yt[va], Mt[va]).item()
            if v > best:
                best, best_state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
    model.load_state_dict(best_state)
    return model


def placebo_states(S: np.ndarray, train: np.ndarray, te: np.ndarray, rng, gap: int = 30) -> np.ndarray:
    """Every training and test day gets the state of a random *earlier* training day, at least ``gap`` sessions back,
    so the placebo breaks the link between state and day without ever seeing the future (a later day's track record
    would contain this day's own outcome). Days with no such earlier day get a zero state."""
    out = S.copy()
    for d in np.r_[train, te]:
        pool = train[train <= d - gap]
        out[d] = S[rng.choice(pool)] if len(pool) else 0.0
    return out


def walk_forward(dd, state: pd.DataFrame, experts: dict, test_years, seeds=(0, 1, 2, 3, 4), mode: str = "gate"):
    """Gate trained per year on all earlier out-of-sample days (purged), applied to the year. Returns (scores, weights,
    models). ``mode``: gate, twin or placebo (the state's days shuffled within the training window and the test year)."""
    names = list(experts)
    Z = np.stack([np.nan_to_num(zscore_days(experts[n], dd.exists)) for n in names], -1).astype("float32")
    Y = np.nan_to_num(dd.Y).astype("float32")
    M = dd.labelled & np.all([~np.isnan(experts[n]) for n in names], axis=0)
    have = np.flatnonzero(M.any(1))
    S = state.to_numpy().astype("float32")
    scores = np.full((dd.D, dd.nmax), np.nan, "float32")
    weights = pd.DataFrame(np.nan, index=dd.sessions, columns=names)
    models = {}
    for year in test_years:
        te = np.flatnonzero((dd.sessions.year == year) & dd.exists.any(1))
        start = te[0]
        train = have[have < start - PURGE]
        outs, ws = [], []
        for seed in seeds:
            S_use = S.copy()
            if mode == "placebo":
                S_use = placebo_states(S, train, te, np.random.default_rng(1000 + seed))
            model = fit_gate(S_use, Z, Y, M.astype(bool), train, "twin" if mode == "twin" else "gate", seed)
            with torch.no_grad():
                st = torch.tensor(S_use[te])
                outs.append(model(st, torch.tensor(Z[te])).numpy())
                ws.append(model.weights(st).numpy())
            models[(year, seed)] = model
        scores[te] = np.where(dd.exists[te] & np.all([~np.isnan(experts[n][te]) for n in names], axis=0), np.mean(outs, 0), np.nan)
        weights.iloc[te] = np.mean(ws, 0)
    return scores, weights, models
