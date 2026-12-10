"""Lesson 3: stocks as points on a sphere, and the anchor graphs built from them.

The idea. Take a stock's residual returns (after removing the market) over a window of W days, standardise
them, and scale the resulting W numbers to length one. The stock becomes a point on a unit sphere, and the
cosine of the angle between two stocks is the correlation of their residual returns. Close points move
together; points at right angles are unrelated.

For four windows (3 months to 3 years) each stock's 15 nearest points form its peer group at that horizon:
an "anchor graph". From the graphs and the latest week's moves come the quantities lesson 3 tests:

    z5            the stock's own move: 5-day residual return, scaled by its usual daily residual volatility
    peer_W        its peers' move: the correlation-weighted average z5 of its 15 peers at anchor W
    disloc_W      dislocation: z5 - peer_W (the stock's move relative to where its peers went)
    migration     how much its 3-month peer group differs from its 3-year one (1 - Jaccard overlap), both chosen
                  from the stocks placed in both windows
    twist         how much less it now moves with its 3-year peers (mean over them of rho_750 - rho_63)
    compression   average correlation of raw returns across the universe over 3 months (one number a day),
                  and compression_z, that number against its own values over the trailing 500 sessions (~2 years)

Timing. Everything for day t uses returns up to and including day t, known at t's close. The forward
return being predicted is entered at the close of t+1 (see imvf.research.labels), so nothing overlaps.
Graphs are rebuilt at least every 5 sessions and whenever the universe changes, from returns up to the
rebuild day, and used from that day until the next rebuild.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from imvf.data.membership import Membership

WINDOWS = (63, 250, 500, 750)
K = 15
EVERY = 5
MIN_COVER = 0.8          # a stock needs returns on at least 80% of a window's sessions to be placed in it
BETA_WIN, VOL_WIN = 250, 60


# ---------------------------------------------------------------------------------------------
# Returns on one calendar
# ---------------------------------------------------------------------------------------------

@dataclass
class Returns:
    sessions: pd.DatetimeIndex     # the market calendar (every session with any price row)
    stocks: pd.Index               # columns of the matrices below
    R: np.ndarray                  # (T, S) daily returns; NaN when there is no row or the return spans a gap
    m: np.ndarray                  # (T,) market return: equal-weighted over that day's Nifty 500 members
    beta: np.ndarray               # (T, S) trailing BETA_WIN-session beta to the market, through day t
    sigma: np.ndarray              # (T, S) trailing VOL_WIN-session volatility of daily residual returns
    z5: np.ndarray                 # (T, S) 5-day residual return through day t, in units of its own volatility


def market_return(prices: pd.DataFrame, spells: pd.DataFrame, sessions: pd.DatetimeIndex) -> np.ndarray:
    """Equal-weighted daily return of the stocks that are Nifty 500 members that day."""
    m = Membership(spells.rename(columns={"stock_id": "symbol"}), pd.Timestamp("2010-01-01"), prices["date"].max(), None)
    member = m.mask(prices[["stock_id", "date"]]).to_numpy()
    return prices.loc[member].groupby("date")["ret"].mean().reindex(sessions).to_numpy()


def _rolling_mean(x: np.ndarray, w: int, min_frac: float) -> np.ndarray:
    return pd.DataFrame(x).rolling(w, min_periods=int(np.ceil(min_frac * w))).mean().to_numpy()


def build_returns(prices: pd.DataFrame, spells: pd.DataFrame, stocks) -> Returns:
    """Wide daily returns for ``stocks``, the market return, trailing beta and volatility, and z5."""
    sessions = pd.DatetimeIndex(sorted(prices["date"].unique()))
    stocks = pd.Index(sorted(set(stocks)))
    sub = prices[prices["stock_id"].isin(stocks)]
    ret = sub.pivot(index="date", columns="stock_id", values="ret").reindex(index=sessions, columns=stocks)
    present = sub.pivot(index="date", columns="stock_id", values="adj_close").reindex(index=sessions, columns=stocks).notna()
    after_gap = ~present.shift(1, fill_value=True)               # the row before is missing: return spans a gap
    R = ret.where(~after_gap).to_numpy(dtype="float64")
    m = market_return(prices, spells, sessions)
    Mm = np.where(np.isnan(R), np.nan, m[:, None])               # market, on the days each stock has a return
    Er, Em = _rolling_mean(R, BETA_WIN, MIN_COVER), _rolling_mean(Mm, BETA_WIN, MIN_COVER)
    Erm, Emm = _rolling_mean(R * Mm, BETA_WIN, MIN_COVER), _rolling_mean(Mm ** 2, BETA_WIN, MIN_COVER)
    with np.errstate(invalid="ignore", divide="ignore"):
        beta = (Erm - Er * Em) / (Emm - Em ** 2)
    e = R - beta * m[:, None]
    sigma = pd.DataFrame(e).rolling(VOL_WIN, min_periods=int(np.ceil(MIN_COVER * VOL_WIN))).std().to_numpy()
    s5r = pd.DataFrame(R).rolling(5, min_periods=4).sum().to_numpy()
    s5m = pd.DataFrame(Mm).rolling(5, min_periods=4).sum().to_numpy()
    n5 = pd.DataFrame(~np.isnan(R)).rolling(5, min_periods=1).sum().to_numpy()      # 4 or 5 days summed
    with np.errstate(invalid="ignore", divide="ignore"):
        z5 = (s5r - beta * s5m) / (sigma * np.sqrt(n5))
    return Returns(sessions, stocks, R, m, beta, sigma, z5)


# ---------------------------------------------------------------------------------------------
# The sphere: correlations of residual returns within a window
# ---------------------------------------------------------------------------------------------

def window_correlation(ret: Returns, t: int, W: int, cols: np.ndarray, residual: bool = True):
    """Correlations among ``cols`` (column indices) over the W sessions ending at session index t.

    With ``residual`` the market is first removed from each stock by a regression within the window, so
    the correlation is between residual returns: the cosine of the angle between the stocks' points on the
    sphere. A stock enters only if it has returns on at least MIN_COVER of the window. Correlations use, for
    each pair, the days both have returns. Returns (columns kept, correlation matrix).
    """
    lo = t - W + 1
    if lo < 0:
        return np.array([], dtype=int), np.zeros((0, 0))
    X = ret.R[lo:t + 1][:, cols]
    ok = (~np.isnan(X)).sum(0) >= MIN_COVER * W
    X, cols = X[:, ok], cols[ok]
    if len(cols) < 2:
        return cols, np.zeros((len(cols), len(cols)))
    mask = ~np.isnan(X)
    if residual:
        mm = ret.m[lo:t + 1]
        Mx = np.where(mask, mm[:, None], np.nan)
        cov = np.nanmean((X - np.nanmean(X, 0)) * (Mx - np.nanmean(Mx, 0)), 0)
        b = cov / np.nanvar(Mx, 0)
        X = X - b * mm[:, None]
    Z = (X - np.nanmean(X, 0)) / np.nanstd(X, 0)
    Z = np.where(mask, Z, 0.0)
    n = mask.T.astype(float) @ mask.astype(float)                 # days both stocks have returns
    rho = np.clip((Z.T @ Z) / np.maximum(n, 1), -1, 1)
    np.fill_diagonal(rho, 1.0)
    return cols, rho


def neighbours(rho: np.ndarray, k: int = K):
    """Each stock's k most correlated other stocks, and weights proportional to positive correlation."""
    r = rho.copy()
    np.fill_diagonal(r, -np.inf)
    k = min(k, len(r) - 1)
    idx = np.argsort(-r, axis=1)[:, :k]
    w = np.clip(np.take_along_axis(rho, idx, axis=1), 0, None)
    s = w.sum(1, keepdims=True)
    w = np.where(s > 0, w / np.where(s > 0, s, 1), 1.0 / k)
    return idx, w


# ---------------------------------------------------------------------------------------------
# Daily geometry features for the panel
# ---------------------------------------------------------------------------------------------

FEATURES = ["z5"] + [f"peer_{W}" for W in WINDOWS] + [f"disloc_{W}" for W in WINDOWS] + \
           ["migration", "twist", "compression", "compression_z"]


def build_geometry(panel: pd.DataFrame, ret: Returns, windows=WINDOWS, k: int = K, every: int = EVERY,
                   comp_sessions: int = 500, verbose: bool = True) -> pd.DataFrame:
    """Geometry features for every (date, stock_id) row of ``panel``.

    Peers are drawn from the stocks in the panel's universe on the rebuild day. Returns a DataFrame with
    the panel's ``date`` and ``stock_id`` and the columns in FEATURES (NaN where a stock lacks the history
    for a window, or entered the universe after the latest rebuild).
    """
    col_of = {s: j for j, s in enumerate(ret.stocks)}
    sess_index = {d: i for i, d in enumerate(ret.sessions)}
    by_day = {d: np.array([col_of[s] for s in g["stock_id"]]) for d, g in panel.groupby("date", sort=True)}
    days = sorted(by_day)
    T, S = len(ret.sessions), len(ret.stocks)
    out = {f: np.full((T, S), np.nan) for f in FEATURES}
    comp_hist, last_rebuild, last_universe, graph = [], None, None, None
    n_rebuilds = 0
    for d in days:
        t = sess_index[d]
        universe = np.sort(by_day[d])
        if last_rebuild is None or t - last_rebuild >= every or not np.array_equal(universe, last_universe):
            graph = {}
            for W in windows:
                cols, rho = window_correlation(ret, t, W, universe)
                if len(cols) > k:
                    idx, w = neighbours(rho, k)
                    graph[W] = {"cols": cols, "nbr": cols[idx], "w": w, "rho": rho, "pos": {c: i for i, c in enumerate(cols)}}
            # migration and twist: 3-month peers against 3-year peers
            mig, twi = {}, {}
            if windows[0] in graph and windows[-1] in graph:
                gs, gl = graph[windows[0]], graph[windows[-1]]
                # Migration compares peer sets drawn from the SAME candidates: stocks placed in both windows.
                # Otherwise a recent listing could be a 3-month peer but never a 3-year one, and migration
                # would rise merely because a stock's sector had new listings.
                common = np.array(sorted(set(gs["pos"]) & set(gl["pos"])))
                if len(common) > k:
                    ps, pl = [gs["pos"][c] for c in common], [gl["pos"][c] for c in common]
                    ns, _ = neighbours(gs["rho"][np.ix_(ps, ps)], k)
                    nl, _ = neighbours(gl["rho"][np.ix_(pl, pl)], k)
                    for i, c in enumerate(common):
                        a, b = set(common[ns[i]]), set(common[nl[i]])
                        mig[c] = 1 - len(a & b) / len(a | b)
                for c in set(gs["pos"]) & set(gl["pos"]):
                    lp = [j for j in gl["nbr"][gl["pos"][c]] if j in gs["pos"]]
                    if lp:
                        twi[c] = float(np.mean([gl["rho"][gl["pos"][c], gl["pos"][j]] - gs["rho"][gs["pos"][c], gs["pos"][j]] for j in lp]))
            graph["migration"], graph["twist"] = mig, twi
            cols_raw, rho_raw = window_correlation(ret, t, windows[0], universe, residual=False)
            comp = rho_raw[np.triu_indices(len(cols_raw), 1)].mean() if len(cols_raw) > 1 else np.nan
            comp_hist.append((t, comp))
            hist = np.array([v for (tt, v) in comp_hist if t - tt < comp_sessions and np.isfinite(v)])
            graph["compression"] = comp
            enough = len(hist) >= 0.5 * comp_sessions / every
            graph["compression_z"] = (comp - hist.mean()) / hist.std() if enough and hist.std() > 0 else np.nan
            last_rebuild, last_universe = t, universe
            n_rebuilds += 1
        z = ret.z5[t]
        out["z5"][t, universe] = z[universe]
        for W in windows:
            g = graph.get(W)
            if g is None:
                continue
            zn = z[g["nbr"]]                                      # (n, k) peers' moves today
            ok = np.isfinite(zn)
            wsum = (g["w"] * ok).sum(1)
            peer = np.where(wsum > 0, (g["w"] * np.where(ok, zn, 0)).sum(1) / np.where(wsum > 0, wsum, 1), np.nan)
            live = np.isin(g["cols"], universe)                   # still in today's universe
            out[f"peer_{W}"][t, g["cols"][live]] = peer[live]
            out[f"disloc_{W}"][t, g["cols"][live]] = z[g["cols"][live]] - peer[live]
        for c, v in graph["migration"].items():
            out["migration"][t, c] = v
        for c, v in graph["twist"].items():
            out["twist"][t, c] = v
        out["compression"][t, universe] = graph["compression"]
        out["compression_z"][t, universe] = graph["compression_z"]
    if verbose:
        print(f"geometry: {len(days)} days, {n_rebuilds} graph rebuilds")
    rows = np.array([sess_index[d] for d in panel["date"]])
    cols = np.array([col_of[s] for s in panel["stock_id"]])
    feats = pd.DataFrame({f: out[f][rows, cols] for f in FEATURES}, index=panel.index)
    return pd.concat([panel[["date", "stock_id"]], feats], axis=1)


def same_industry_share(panel: pd.DataFrame, ret: Returns, industry: pd.Series, dates, W: int = 250, k: int = K):
    """Check on the geometry: what share of each stock's correlation peers share its (current) NSE industry,
    against what random peers from the same universe would give. Industry labels are descriptive only."""
    col_of = {s: j for j, s in enumerate(ret.stocks)}
    sess_index = {d: i for i, d in enumerate(ret.sessions)}
    rows = []
    for d in dates:
        uni = panel.loc[panel["date"] == d, "stock_id"]
        cols, rho = window_correlation(ret, sess_index[d], W, np.sort(np.array([col_of[s] for s in uni])))
        if len(cols) <= k:
            continue
        idx, _ = neighbours(rho, k)
        lab = industry.reindex(ret.stocks[cols]).to_numpy()
        known = pd.notna(lab)
        same = np.array([np.mean(lab[idx[i]][known[idx[i]]] == lab[i]) for i in range(len(cols))
                         if known[i] and known[idx[i]].any()])          # among labelled peers, like the chance baseline
        counts = pd.Series(lab[known]).value_counts()
        n = known.sum()
        chance = float(((counts * (counts - 1)) / (n * (n - 1))).sum())   # a random other stock shares the label
        rows.append({"date": d, "stocks": int(n), "same_industry_share": float(same.mean()), "chance": chance})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# The lens: PCA of the market and a 2D map of the sphere (descriptive only)
# ---------------------------------------------------------------------------------------------

def pca_of_correlation(rho: np.ndarray, n: int = 5):
    """Top ``n`` eigenvalues (as shares of total variance) and eigenvectors of a correlation matrix."""
    vals, vecs = np.linalg.eigh(rho)
    order = np.argsort(vals)[::-1][:n]
    return vals[order] / vals.sum(), vecs[:, order]


def subspace_overlap(U: np.ndarray, V: np.ndarray) -> float:
    """How much two k-dimensional subspaces coincide: mean squared cosine of their principal angles
    (1 = identical, about k / n for unrelated random subspaces of an n-dimensional space)."""
    return float(np.linalg.norm(U.T @ V) ** 2 / U.shape[1])


def mds_2d(rho: np.ndarray) -> np.ndarray:
    """Classical multidimensional scaling of points on the sphere: the chord between two unit vectors with
    correlation rho has length sqrt(2 (1 - rho)). Returns 2D coordinates that best preserve those chords."""
    d2 = 2 * (1 - rho)
    n = len(rho)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ d2 @ J
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1][:2]
    return vecs[:, order] * np.sqrt(np.maximum(vals[order], 0))

