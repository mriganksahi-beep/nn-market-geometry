"""Lesson 4b: combining predictions, and two standard ways to trade less.

combine    the equal-weight average of several models' daily cross-sectional z-scores (weights fixed, not fitted)
smooth     each stock's score becomes the mean of its z-scores over its last five sessions in the universe:
           a prediction that flickers day to day stops forcing trades
buffered   weekly portfolios with a holding buffer: a name enters when it is in the top tenth, but once held
           it stays while it remains in the top 30%. Most turnover comes from names hovering near the
           cut-off; the buffer stops paying costs to swap them back and forth.

Portfolios are rebalanced every five sessions; five copies started on consecutive days are averaged
(one rebalances each day), and returns and costs are reported exactly as in ``portfolio``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from imvf.research.costs import cost_per_side

from nmg.metrics import zscore_days
from nmg.tensors import DayData

HOLD = 5


def combine(dd: DayData, *scores: np.ndarray) -> np.ndarray:
    """Equal-weight average of the models' daily z-scores (a stock missing from one model uses the others)."""
    return np.nanmean([zscore_days(s, dd.exists) for s in scores], axis=0)


def smooth(dd: DayData, score: np.ndarray, window: int = HOLD) -> np.ndarray:
    """Each stock's mean daily z-score over its last ``window`` sessions in the universe (fewer if it is new)."""
    z = zscore_days(score, dd.exists)
    long = pd.DataFrame({"day": np.nonzero(dd.exists)[0], "slot": np.nonzero(dd.exists)[1]})
    long["id"] = dd.ids[long["day"], long["slot"]]
    long["z"] = z[long["day"], long["slot"]]
    long = long.sort_values(["id", "day"])
    long["sm"] = long.groupby("id", sort=False)["z"].transform(lambda x: x.rolling(window, min_periods=1).mean())
    out = np.full(score.shape, np.nan, "float32")
    out[long["day"].to_numpy(), long["slot"].to_numpy()] = long["sm"].to_numpy()
    return out


def _pick(order_ids: list, held: set | None, k: int, keep_n: int) -> set:
    """Top-k by order; with a buffer, held names still within the first keep_n places are kept first."""
    if held is None:
        return set(order_ids[:k])
    kept = [s for s in order_ids[:keep_n] if s in held][:k]
    fill = [s for s in order_ids if s not in set(kept)][: k - len(kept)]
    return set(kept) | set(fill)


def buffered_portfolios(dd: DayData, score: np.ndarray, fwd: np.ndarray, cost: np.ndarray, days, mask=None,
                        enter: float = 0.10, keep: float = 0.30, buffer: bool = True, min_names: int = 50) -> pd.DataFrame:
    """Like portfolio.decile_portfolios, with an optional holding buffer (enter top ``enter``, stay while in top ``keep``)."""
    days = np.asarray(days)
    ok_all = dd.exists & ~np.isnan(fwd) & (True if mask is None else mask)
    mid = cost_per_side("mid")
    rows, book = [], {}
    for j, d in enumerate(days):
        ok = ok_all[d] & ~np.isnan(score[d])
        if ok.sum() < min_names:
            continue
        idx = np.flatnonzero(ok)
        order = idx[np.argsort(-score[d, idx], kind="stable")]              # best first
        ids_best = list(dd.ids[d, order])
        n, k = len(idx), max(1, int(round(len(idx) / 10)))
        keep_n = int(round(n * keep))
        prev = book.get(days[j - HOLD]) if j >= HOLD else None
        top = _pick(ids_best, prev[0] if (prev and buffer) else None, k, keep_n)
        bot = _pick(ids_best[::-1], prev[1] if (prev and buffer) else None, k, keep_n)
        book[d] = (top, bot)
        slot_of = dict(zip(dd.ids[d, idx], idx))
        day_cost = dict(zip(dd.ids[d, idx], cost[d, idx]))
        r_top = np.mean([fwd[d, slot_of[s]] for s in top])
        r_bot = np.mean([fwd[d, slot_of[s]] for s in bot])
        if prev is not None:
            def switch(now, before):
                return (sum(day_cost[s] for s in now - before) + sum(day_cost.get(s, mid) for s in before - now)) / k
            c_top, c_bot, turn = switch(top, prev[0]), switch(bot, prev[1]), len(top - prev[0]) / k
        else:
            c_top = c_bot = turn = np.nan
        rows.append({"date": dd.sessions[d], "top": r_top, "bottom": r_bot, "universe": np.nanmean(fwd[d, idx]),
                     "turnover": turn, "cost_top": c_top, "cost_bottom": c_bot})
    return pd.DataFrame(rows).set_index("date")
