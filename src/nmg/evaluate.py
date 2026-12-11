"""IC summaries and day-by-day comparisons, with the block bootstrap from india-ml-vs-factors."""
from __future__ import annotations

import datetime
import json
import os

import numpy as np
import pandas as pd

from imvf.research.metrics import block_bootstrap_ci

from nmg.metrics import daily_ic
from nmg.tensors import DayData


def ic_series(dd: DayData, score: np.ndarray, days, mask=None) -> pd.Series:
    """Daily IC; ``mask`` (D, N) restricts each day to a sub-universe (e.g. the 100 most liquid)."""
    m = dd.labelled if mask is None else dd.labelled & mask
    return daily_ic(score, dd.Y, m, dd.sessions, days=days)


def summarize(dd: DayData, scores: dict, name: str, days, mask=None, alpha: float = 0.05) -> dict:
    ic = ic_series(dd, scores[name], days, mask)
    est, lo, hi = block_bootstrap_ci(ic, alpha=alpha)
    return {"signal": name, "mean_ic": est, "ci_low": lo, "ci_high": hi, "days": int(ic.notna().sum()),
            "share_days_positive": float((ic.dropna() > 0).mean())}


def compare(dd: DayData, scores: dict, a: str, b: str, days, mask=None, alpha: float = 0.05) -> dict:
    """IC(a) - IC(b) on identical days, with a block-bootstrap CI (coverage 1 - alpha)."""
    d = (ic_series(dd, scores[a], days, mask) - ic_series(dd, scores[b], days, mask)).dropna()
    est, lo, hi = block_bootstrap_ci(d, alpha=alpha)
    return {"comparison": f"{a} − {b}", "diff": est, "ci_low": lo, "ci_high": hi, "days": len(d)}


def by_year(dd: DayData, scores: dict, names, days, mask=None) -> pd.DataFrame:
    return pd.DataFrame({n: ic_series(dd, scores[n], days, mask).groupby(dd.sessions[days].year).mean() for n in names})


def log_trials(path: str, lesson: int, rows: pd.DataFrame, config: dict, note: str = "") -> None:
    """Append every evaluated configuration to the project trial log (for multiple-testing counts)."""
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    extra = [c for c in rows.columns if c not in ("signal", "mean_ic", "ci_low", "ci_high", "days", "share_days_positive")]
    out = pd.DataFrame([{"time": stamp, "lesson": lesson, "name": r["signal"],
                         "config": json.dumps(config | {c: r[c] for c in extra}, default=str),
                         "mean_ic": r["mean_ic"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "days": r["days"],
                         "note": note} for _, r in rows.iterrows()])
    out.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def block_bootstrap_group_diff(values: pd.Series, in_group: pd.Series, block: int = 60, n_boot: int = 2000,
                               seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """mean(values on group days) - mean(values on other days), with a circular block-bootstrap interval.

    Days are resampled in blocks of consecutive days, keeping each day's value and group together, so the
    interval respects both the autocorrelation of daily ICs and the clustering of group days in time.
    """
    df = pd.DataFrame({"v": values, "g": in_group}).dropna()
    v, g = df["v"].to_numpy(float), df["g"].to_numpy(bool)
    n = len(v)
    if n < 2 * block or g.all() or not g.any():
        raise ValueError("not enough days in both groups for a block bootstrap")
    stat = lambda vv, gg: vv[gg].mean() - vv[~gg].mean() if gg.any() and (~gg).any() else np.nan
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    ve, ge = np.concatenate([v, v[:block]]), np.concatenate([g, g[:block]])
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.integers(0, n, n_blocks)])[:n]
        stats[b] = stat(ve[idx], ge[idx])
    lo, hi = np.nanquantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(stat(v, g)), float(lo), float(hi)
