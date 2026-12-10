"""Market states (lesson 3b): how much the universe's stocks are moving together.

Compression is the average pairwise correlation of raw daily returns across a universe over the last 63
sessions, measured at least every 5 sessions and whenever the universe changes, and carried forward; compression_z standardises it against its own values
over the trailing 500 sessions. It is the same quantity nmg.geometry computes for its universe, available here
for any universe without building the full geometry. Everything for day t uses returns up to day t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nmg.geometry import Returns, window_correlation


def compression_series(panel: pd.DataFrame, ret: Returns, W: int = 63, every: int = 5, comp_sessions: int = 500) -> pd.DataFrame:
    """Per panel day: compression and compression_z of that day's universe."""
    col_of = {s: j for j, s in enumerate(ret.stocks)}
    sess_index = {d: i for i, d in enumerate(ret.sessions)}
    rows, hist, last, last_uni = [], [], None, None
    comp = comp_z = np.nan
    for d, g in panel.groupby("date", sort=True):
        t = sess_index[d]
        uni = np.sort([col_of[s] for s in g["stock_id"]])
        if last is None or t - last >= every or not np.array_equal(uni, last_uni):   # same schedule as nmg.geometry
            cols, rho = window_correlation(ret, t, W, uni, residual=False)
            comp = rho[np.triu_indices(len(cols), 1)].mean() if len(cols) > 1 else np.nan
            hist.append((t, comp))
            h = np.array([v for (tt, v) in hist if t - tt < comp_sessions and np.isfinite(v)])
            comp_z = (comp - h.mean()) / h.std() if len(h) >= 0.5 * comp_sessions / every and h.std() > 0 else np.nan
            last, last_uni = t, uni
        rows.append((d, comp, comp_z))
    return pd.DataFrame(rows, columns=["date", "compression", "compression_z"]).set_index("date")
