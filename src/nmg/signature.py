"""Lesson 8: path signatures, a transparent chart reader.

The signature of a path (rough path theory) is the sequence of its iterated integrals. Linear functions of the
signature can approximate any continuous function of the path, and each term has a reading:

    S(x)        net change of x over the window
    S(x, y)     the area-like integral of x then y. S(t, x) - S(x, t) says whether x moved late (+) or early (-) in
                the window; S(x, y) - S(y, x) (the Levy area) says whether x tended to move before y
    S(x, y, z)  third-order: the same ideas one level deeper (e.g. S(t, t, x): how concentrated x's move is at the end)

For each stock-day the last 60 bars form a 4-channel path:
    t   time, 0 to 1 across the window
    p   log close relative to the first bar (starts at 0, ends at the 60-day log return)
    v   log(1 + volume) relative to the first bar
    r   log(high / low), the day's range, as a level: the path starts at 0 (a base point) and jumps to the first
        range, so the signature sees the range's level as well as its changes
Truncated at depth 3: 4 + 16 + 64 = 84 terms; the three pure-time terms are constants and are dropped (81 used). A few
of the 81 rank stocks identically (Δp and (Δp)^3; the range's level, square and cube), so there are 77 distinct rankings.
"""
from __future__ import annotations

import dataclasses
import itertools

import numpy as np

CHANNELS = ("t", "p", "v", "r")
DEPTH = 3


def signature(paths: np.ndarray) -> np.ndarray:
    """Depth-3 signature of piecewise-linear paths, (n, L, d) -> (n, d + d^2 + d^3), by Chen's identity.

    Each linear piece with increment D has signature (1, D, D⊗D/2, D⊗D⊗D/6); concatenating pieces multiplies
    signatures in the tensor algebra, which is the update below (the old S1, S2 on the right-hand sides).
    """
    n, L, d = paths.shape
    S1, S2, S3 = np.zeros((n, d)), np.zeros((n, d, d)), np.zeros((n, d, d, d))
    for k in range(1, L):
        D = (paths[:, k] - paths[:, k - 1]).astype("float64")
        DD = D[:, :, None] * D[:, None, :]
        S3 += (S2[:, :, :, None] * D[:, None, None, :] + S1[:, :, None, None] * DD[:, None, :, :] / 2
               + DD[:, :, :, None] * D[:, None, None, :] / 6)
        S2 += S1[:, :, None] * D[:, None, :] + DD / 2
        S1 += D
    return np.concatenate([S1, S2.reshape(n, -1), S3.reshape(n, -1)], axis=1)


def term_names(channels=CHANNELS, depth: int = DEPTH) -> list[str]:
    return [",".join(w) for k in range(1, depth + 1) for w in itertools.product(channels, repeat=k)]


def constant_terms(names) -> np.ndarray:
    """Pure-time terms (t; t,t; t,t,t) equal 1, 1/2, 1/6 on every path: no information."""
    return np.array([set(n.split(",")) == {"t"} for n in names])


def paths_from_bars(bars: np.ndarray, index: np.ndarray) -> np.ndarray:
    """(n, 60) rows into ``bars`` (log close, open, high, low, vwap, log1p volume) -> (n, 61, 4) paths."""
    g = bars[index]                                                   # (n, 60, 6)
    n, L = index.shape
    t = np.broadcast_to(np.linspace(0, 1, L, dtype="float32"), (n, L))
    p = g[:, :, 0] - g[:, :1, 0]
    v = g[:, :, 5] - g[:, :1, 5]
    r = g[:, :, 2] - g[:, :, 3]
    path = np.stack([t, p, v, r], axis=-1)
    base = np.zeros((n, 1, 4), "float32")                             # base point: only r jumps from it
    return np.concatenate([base, path], axis=1)


def features(ddseq, chunk: int = 20000) -> tuple[np.ndarray, list[str]]:
    """(D, N, F) signature terms for every stock-day with 60 bars of history (NaN elsewhere)."""
    names = term_names()
    keep = ~constant_terms(names)
    out = np.full((ddseq.D, ddseq.nmax, int(keep.sum())), np.nan, "float32")
    days, slots = np.nonzero(ddseq.exists & ddseq.valid)
    for i in range(0, len(days), chunk):
        d, s = days[i:i + chunk], slots[i:i + chunk]
        out[d, s] = signature(paths_from_bars(ddseq.bars, ddseq.index[d, s]))[:, keep]
    return out, [n for n, k in zip(names, keep) if k]


def rank_days(values: np.ndarray, exists: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile ranks minus 0.5 per day and term (as the lessons' other inputs); missing -> 0."""
    out = np.zeros(values.shape, "float32")
    for d in range(values.shape[0]):
        v = values[d]
        ok = exists[d] & np.isfinite(v).all(1)
        n = ok.sum()
        if n:
            r = np.argsort(np.argsort(v[ok], axis=0, kind="stable"), axis=0, kind="stable") + 1
            out[d, ok] = r / n - 0.5
    return out


def day_data(dd, ddseq):
    """``dd`` (the top-200 DayData) with the ranked signature terms as its inputs."""
    raw, names = features(ddseq)
    return dataclasses.replace(dd, X=rank_days(raw, dd.exists), x_cols=names, torch_cache={})


def describe(name: str) -> str:
    """Plain-words reading of a signature term (x, y channels; Δx the net change over the window)."""
    word = {"t": "time", "p": "price", "v": "volume", "r": "daily range"}
    parts = name.split(",")
    if len(parts) == 1:
        return f"{word[parts[0]]}: net change over 60 days" if parts[0] != "r" else "daily range: latest level"
    if len(parts) == 2:
        a, b = parts
        if a == b:
            return f"{word[a]}: size of the net change, |Δ|" if a != "r" else "daily range: latest level"
        if a == "t":
            return f"{word[b]}: latest value minus its 60-day average (has it moved late in the window?)"
        if b == "t":
            return f"{word[a]}: average level over the window (area under its path)"
        if a == "r":
            return f"{word[b]}: change weighted by the daily range (moves made on volatile days)"
        return f"{word[a]} level × {word[b]} change: half the product of their net changes plus a lead-lag area"
    if parts[:2] == ["t", "t"]:
        return f"{word[parts[2]]}: change concentrated at the very end of the window"
    return "third order: " + " → ".join(word[x] for x in parts)


def identical_groups(X: np.ndarray, names, days) -> list[list[int]]:
    """Groups of terms that rank stocks identically on the sample ``days`` (e.g. Δp and (Δp)^3, which is monotone)."""
    sample = X[days].reshape(-1, X.shape[-1])
    groups, seen = [], {}
    for f in range(sample.shape[1]):
        key = sample[:, f].tobytes()
        if key in seen:
            groups[seen[key]].append(f)
        else:
            seen[key] = len(groups)
            groups.append([f])
    return groups
