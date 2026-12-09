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


def ic_series(dd: DayData, score: np.ndarray, days) -> pd.Series:
    return daily_ic(score, dd.Y, dd.labelled, dd.sessions, days=days)


def summarize(dd: DayData, scores: dict, name: str, days) -> dict:
    ic = ic_series(dd, scores[name], days)
    est, lo, hi = block_bootstrap_ci(ic)
    return {"signal": name, "mean_ic": est, "ci_low": lo, "ci_high": hi, "days": int(ic.notna().sum()),
            "share_days_positive": float((ic.dropna() > 0).mean())}


def compare(dd: DayData, scores: dict, a: str, b: str, days) -> dict:
    """IC(a) - IC(b) on identical days, with a block-bootstrap CI."""
    d = (ic_series(dd, scores[a], days) - ic_series(dd, scores[b], days)).dropna()
    est, lo, hi = block_bootstrap_ci(d)
    return {"comparison": f"{a} − {b}", "diff": est, "ci_low": lo, "ci_high": hi, "days": len(d)}


def by_year(dd: DayData, scores: dict, names, days) -> pd.DataFrame:
    return pd.DataFrame({n: ic_series(dd, scores[n], days).groupby(dd.sessions[days].year).mean() for n in names})


def log_trials(path: str, lesson: int, rows: pd.DataFrame, config: dict, note: str = "") -> None:
    """Append every evaluated configuration to the project trial log (for multiple-testing counts)."""
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    extra = [c for c in rows.columns if c not in ("signal", "mean_ic", "ci_low", "ci_high", "days", "share_days_positive")]
    out = pd.DataFrame([{"time": stamp, "lesson": lesson, "name": r["signal"],
                         "config": json.dumps(config | {c: r[c] for c in extra}, default=str),
                         "mean_ic": r["mean_ic"], "ci_low": r["ci_low"], "ci_high": r["ci_high"], "days": r["days"],
                         "note": note} for _, r in rows.iterrows()])
    out.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
