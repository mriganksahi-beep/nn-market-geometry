"""Alpha158: Qlib's published library of 158 daily price-volume features, reimplemented.

Source: Microsoft Qlib, ``qlib/contrib/data/loader.py`` (Alpha158DL) with its default configuration
(kbar, price at window 0 for OPEN/HIGH/LOW/VWAP, and all rolling operators at windows 5, 10, 20, 30, 60).
It is used here as an *outside* library: it was designed for Chinese equities by other people, so
nothing in it was chosen with our results in view. Nothing is added or removed after seeing results.

Every feature is computed on each stock's own trading days (as Qlib does), from adjusted prices.
One difference: Qlib's rolling operators also give values on partial windows (fewer than d past rows); here
those are missing. It does not matter for the universe, whose stocks all have at least 100 bars. Prices:
the adjustment factor is adj_close / close, applied to open, high, low and VWAP; volume is divided by it.

    KBAR (9)    KMID (c-o)/o, KLEN (h-l)/o, KMID2 (c-o)/(h-l), KUP (h-max(o,c))/o, KUP2 .../(h-l),
                KLOW (min(o,c)-l)/o, KLOW2 .../(h-l), KSFT (2c-h-l)/o, KSFT2 (2c-h-l)/(h-l)
    PRICE (4)   OPEN0 o/c, HIGH0 h/c, LOW0 l/c, VWAP0 vwap/c
    ROLLING     29 operators x 5 windows (d = 5, 10, 20, 30, 60):
      ROC   c[t-d]/c            MA   mean(c)/c           STD  std(c)/c
      BETA  slope(c on time)/c  RSQR r^2 of that fit     RESI last residual of that fit / c
      MAX   max(h)/c            MIN  min(l)/c            QTLU, QTLD 80% / 20% quantile of c, / c
      RANK  percentile of c among the window             RSV  (c - min l) / (max h - min l)
      IMAX  position of max h / d   IMIN position of min l / d   IMXD  IMAX - IMIN
      CORR  corr(c, log(v+1))       CORD corr(c/c[-1], log(v/v[-1] + 1))
      CNTP, CNTN, CNTD   share of up days, down days, difference
      SUMP, SUMN, SUMD   gains, losses, net as shares of total absolute change
      VMA   mean(v)/v   VSTD std(v)/v   WVMA std(|ret| v)/mean(|ret| v)
      VSUMP, VSUMN, VSUMD   volume increases / decreases / net as shares of total absolute change
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WINDOWS = (5, 10, 20, 30, 60)
KBAR = ["KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2"]
PRICE = ["OPEN0", "HIGH0", "LOW0", "VWAP0"]
ROLLING = ["ROC", "MA", "STD", "BETA", "RSQR", "RESI", "MAX", "MIN", "QTLU", "QTLD", "RANK", "RSV", "IMAX", "IMIN",
           "IMXD", "CORR", "CORD", "CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD", "VMA", "VSTD", "WVMA",
           "VSUMP", "VSUMN", "VSUMD"]
NAMES = KBAR + PRICE + [f"{op}{d}" for op in ROLLING for d in WINDOWS]
assert len(NAMES) == 158
EPS = 1e-12


def family(name: str) -> str:
    """The Alpha158 family of a feature name (its operator, without the window)."""
    if name in KBAR:
        return "KBAR"
    if name in PRICE:
        return "PRICE"
    return name.rstrip("0123456789")


def adjusted_bars(prices: pd.DataFrame) -> pd.DataFrame:
    """Adjusted open, high, low, close, VWAP and volume (prices needs the raw bar plus adj_close and turnover_inr)."""
    p = prices[["stock_id", "date", "open", "high", "low", "close", "volume", "turnover_inr", "adj_close"]].copy()
    f = p["adj_close"] / p["close"]
    vol = p["volume"].where(p["volume"] > 0)
    vwap = (p["turnover_inr"] / vol).where(lambda v: (v >= p["low"] * 0.999) & (v <= p["high"] * 1.001))
    out = pd.DataFrame({"stock_id": p["stock_id"], "date": p["date"],
                        "c": p["adj_close"], "o": p["open"] * f, "h": p["high"] * f, "l": p["low"] * f,
                        "vwap": vwap * f, "v": (p["volume"] / f).clip(lower=0)})
    # a missing or inconsistent open/high/low (rare in the bhavcopies) falls back to the close
    for k in ("o", "h", "l", "vwap"):
        out[k] = out[k].where(out[k] > 0, out["c"])
    out["h"] = out[["h", "o", "c"]].max(axis=1)
    out["l"] = out[["l", "o", "c"]].min(axis=1)
    return out.sort_values(["stock_id", "date"]).reset_index(drop=True)


def _win(x: np.ndarray, d: int) -> np.ndarray:
    """Windows ending at each row (rows 0..d-2 get all-NaN windows)."""
    pad = np.concatenate([np.full(d - 1, np.nan), x])
    return sliding_window_view(pad, d)


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    return np.concatenate([np.full(min(k, len(x)), np.nan), x[:max(len(x) - k, 0)]]) if k else x


def _corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    am, bm = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    den = np.sqrt((am ** 2).sum(1) * (bm ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > EPS, (am * bm).sum(1) / den, np.nan)


def _one_stock(b: pd.DataFrame) -> dict:
    c, o, h, l, vw, v = (b[k].to_numpy("float64") for k in ("c", "o", "h", "l", "vwap", "v"))
    out = {}
    rng_ = h - l + EPS
    out["KMID"], out["KLEN"], out["KMID2"] = (c - o) / o, (h - l) / o, (c - o) / rng_
    out["KUP"], out["KUP2"] = (h - np.maximum(o, c)) / o, (h - np.maximum(o, c)) / rng_
    out["KLOW"], out["KLOW2"] = (np.minimum(o, c) - l) / o, (np.minimum(o, c) - l) / rng_
    out["KSFT"], out["KSFT2"] = (2 * c - h - l) / o, (2 * c - h - l) / rng_
    out["OPEN0"], out["HIGH0"], out["LOW0"], out["VWAP0"] = o / c, h / c, l / c, vw / c

    c1, v1 = _shift(c, 1), _shift(v, 1)
    dc, dv = c - c1, v - v1
    ret = c / c1 - 1
    logv = np.log(v + 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cord_v = np.log(v / v1 + 1)
    for d in WINDOWS:
        C, H, L, V = _win(c, d), _win(h, d), _win(l, d), _win(v, d)
        t = np.arange(d) - (d - 1) / 2
        sxx = (t ** 2).sum()
        cm = C.mean(1)
        slope = ((C - cm[:, None]) * t).sum(1) / sxx
        syy = ((C - cm[:, None]) ** 2).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"ROC{d}"] = _shift(c, d) / c
            out[f"MA{d}"] = cm / c
            out[f"STD{d}"] = C.std(1, ddof=1) / c
            out[f"BETA{d}"] = slope / c
            out[f"RSQR{d}"] = np.where(syy > EPS, slope ** 2 * sxx / syy, np.nan)
            out[f"RESI{d}"] = (c - (cm + slope * t[-1])) / c
            hmax, lmin = H.max(1), L.min(1)
            out[f"MAX{d}"], out[f"MIN{d}"] = hmax / c, lmin / c
            out[f"QTLU{d}"] = np.quantile(C, 0.8, axis=1) / c
            out[f"QTLD{d}"] = np.quantile(C, 0.2, axis=1) / c
            last = C[:, -1:]
            out[f"RANK{d}"] = ((C < last).sum(1) + ((C == last).sum(1) + 1) / 2) / d
            out[f"RSV{d}"] = (c - lmin) / (hmax - lmin + EPS)
            imax = (np.nanargmax(np.where(np.isnan(H), -np.inf, H), 1) + 1) / d
            imin = (np.nanargmin(np.where(np.isnan(L), np.inf, L), 1) + 1) / d
            out[f"IMAX{d}"], out[f"IMIN{d}"], out[f"IMXD{d}"] = imax, imin, imax - imin
            out[f"CORR{d}"] = _corr(C, _win(logv, d))
            out[f"CORD{d}"] = _corr(_win(ret + 1, d), _win(cord_v, d))
            DC, DV = _win(dc, d), _win(dv, d)
            out[f"CNTP{d}"] = (DC > 0).mean(1)
            out[f"CNTN{d}"] = (DC < 0).mean(1)
            out[f"CNTD{d}"] = out[f"CNTP{d}"] - out[f"CNTN{d}"]
            absc = np.abs(DC).sum(1) + EPS
            out[f"SUMP{d}"] = np.clip(DC, 0, None).sum(1) / absc
            out[f"SUMN{d}"] = np.clip(-DC, 0, None).sum(1) / absc
            out[f"SUMD{d}"] = out[f"SUMP{d}"] - out[f"SUMN{d}"]
            out[f"VMA{d}"] = V.mean(1) / (v + EPS)
            out[f"VSTD{d}"] = V.std(1, ddof=1) / (v + EPS)
            W = _win(np.abs(ret) * v, d)
            out[f"WVMA{d}"] = W.std(1, ddof=1) / (W.mean(1) + EPS)
            absv = np.abs(DV).sum(1) + EPS
            out[f"VSUMP{d}"] = np.clip(DV, 0, None).sum(1) / absv
            out[f"VSUMN{d}"] = np.clip(-DV, 0, None).sum(1) / absv
            out[f"VSUMD{d}"] = out[f"VSUMP{d}"] - out[f"VSUMN{d}"]
        # windows touching the first d rows (no full history, or a NaN from a shift) stay NaN
        partial = np.isnan(C).any(1) | np.isnan(_win(dc, d)).any(1)
        for name in (f"{op}{d}" for op in ROLLING):
            out[name] = np.where(partial, np.nan, out[name])
    return out


def alpha158(prices: pd.DataFrame, stock_ids=None, keep: pd.DataFrame | None = None) -> pd.DataFrame:
    """The 158 features for every (stock_id, date) row of ``prices`` (restricted to ``stock_ids`` if given).

    Each stock's features are computed on its full history, but only the rows listed in ``keep``
    (columns stock_id, date; e.g. the panel's rows) are returned, which keeps memory low.
    Returns stock_id, date and the 158 columns (float32; infinities set to NaN).
    """
    bars = adjusted_bars(prices if stock_ids is None else prices[prices["stock_id"].isin(set(stock_ids))])
    wanted = None if keep is None else {s: d.to_numpy() for s, d in keep.groupby("stock_id")["date"]}
    parts = []
    for sid, b in bars.groupby("stock_id", sort=False):
        feats = _one_stock(b)
        rows = np.ones(len(b), bool) if wanted is None else np.isin(b["date"].to_numpy(), wanted.get(sid, []))
        if not rows.any():
            continue
        block = np.column_stack([feats[k][rows] for k in NAMES]).astype("float32")
        block[~np.isfinite(block)] = np.nan
        df = pd.DataFrame(block, columns=NAMES)
        df.insert(0, "date", b["date"].to_numpy()[rows])
        df.insert(0, "stock_id", sid)
        parts.append(df)
        del feats
    return pd.concat(parts, ignore_index=True)


def rank_library(panel: pd.DataFrame, lib: pd.DataFrame, prefix: str = "a_") -> tuple[np.ndarray, list[str]]:
    """Each library feature ranked across the day's stocks, in (0, 1], aligned to the panel's rows.

    Ranking uses only the stocks in the day's universe (the panel's rows), like the ten features.
    Returns a float32 array (rows x 158), built a few columns at a time to keep memory low.
    """
    pos = pd.MultiIndex.from_frame(lib[["stock_id", "date"]]).get_indexer(pd.MultiIndex.from_frame(panel[["stock_id", "date"]]))
    out = np.full((len(panel), len(NAMES)), np.nan, dtype="float32")
    dates = panel["date"].to_numpy()
    for j in range(0, len(NAMES), 16):
        cols = NAMES[j:j + 16]
        vals = lib[cols].to_numpy()[pos]
        vals[pos < 0] = np.nan
        block = pd.DataFrame(vals, columns=cols)
        out[:, j:j + 16] = block.groupby(dates).rank(pct=True, method="average").to_numpy("float32")
    return out, [prefix + n for n in NAMES]
