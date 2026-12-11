"""From scores to portfolios: is a prediction worth trading after costs?

Each day the stocks are sorted by score into tenths (deciles). A portfolio formed on day t is bought
at the close of t+1 and held five sessions (the label's own timing), so on any day five portfolios,
formed on consecutive days, are alive at once; averaging them is the same as running five staggered
weekly portfolios. Reported:

    spread    top decile minus bottom decile (needs shorting: stock futures cover most of the top 200)
    excess    top decile minus the equal-weighted universe (long-only, what a fund can always do)
    turnover  share of the top decile replaced when that cohort rebalances, five sessions later
    net       after imvf's Indian cash-equity cost per side (also charged on the short leg, which in practice
              would trade through futures at a different cost) (STT, exchange, stamp, brokerage, plus
              impact by the stock's liquidity tercile within the day's universe), charged on every
              name that enters or leaves

Returns are annualised as mean 5-day return x 252 / 5. Intervals come from the block bootstrap of
the daily series (blocks of 60 days absorb the overlap between consecutive 5-day returns).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from imvf.research.costs import cost_per_side
from imvf.research.metrics import block_bootstrap_ci

from nmg.tensors import DayData

HOLD = 5
ANNUAL = 252 / HOLD


def liquidity_cost(dd: DayData, tv126: np.ndarray, scenario: str = "base") -> np.ndarray:
    """(D, N) per-side cost of each stock: by its tercile of 126-day traded value within the day's universe."""
    tv = np.where(dd.exists, tv126, np.nan)
    pct = pd.DataFrame(tv).rank(axis=1, pct=True).to_numpy()
    cost = np.full(tv.shape, np.nan)
    for name, lo, hi in (("low", 0, 1 / 3), ("mid", 1 / 3, 2 / 3), ("high", 2 / 3, 1.01)):
        cost[(pct > lo) & (pct <= hi)] = cost_per_side(name, scenario)
    cost[dd.exists & np.isnan(cost)] = cost_per_side("mid", scenario)
    return cost


def decile_portfolios(dd: DayData, score: np.ndarray, fwd: np.ndarray, cost: np.ndarray, days,
                      mask=None, min_names: int = 50) -> pd.DataFrame:
    """Day-by-day 5-day returns of the top and bottom deciles and the universe, with each cohort's trading cost."""
    days = np.asarray(days)
    ok_all = dd.exists & ~np.isnan(fwd) & (True if mask is None else mask)
    rows, prev = [], {}
    for j, d in enumerate(days):
        ok = ok_all[d] & ~np.isnan(score[d])
        if ok.sum() < min_names:
            continue
        idx = np.flatnonzero(ok)
        order = idx[np.argsort(score[d, idx], kind="stable")]
        k = max(1, int(round(len(idx) / 10)))
        top, bot = order[-k:], order[:k]
        # stock identity across days: the panel slot is per day, so compare by (day, slot) -> row -> stock id
        top_ids, bot_ids = set(dd.ids[d, top]), set(dd.ids[d, bot])
        c_top = c_bot = np.nan
        if j >= HOLD and days[j - HOLD] in prev:                     # the same cohort, five sessions earlier
            pt, pb = prev[days[j - HOLD]]
            c_top = _switch_cost(top_ids, pt, dd, d, top, cost) / k
            c_bot = _switch_cost(bot_ids, pb, dd, d, bot, cost) / k
            turn = len(top_ids - pt) / k
        else:
            turn = np.nan
        prev[d] = (top_ids, bot_ids)
        rows.append({"date": dd.sessions[d], "top": np.nanmean(fwd[d, top]), "bottom": np.nanmean(fwd[d, bot]),
                     "universe": np.nanmean(fwd[d, idx]), "turnover": turn, "cost_top": c_top, "cost_bottom": c_bot})
    return pd.DataFrame(rows).set_index("date")


def _switch_cost(now: set, before: set, dd: DayData, d: int, slots, cost) -> float:
    """Cost of buying the names that enter plus selling those that leave (leavers charged at a mid-liquidity rate
    if they are no longer in the universe, else at their current rate)."""
    cmap = dict(zip(dd.ids[d, slots], cost[d, slots]))
    day_cost = dict(zip(dd.ids[d][dd.exists[d]], cost[d][dd.exists[d]]))
    mid = cost_per_side("mid")
    enter = sum(cmap[s] for s in now - before)
    leave = sum(day_cost.get(s, mid) for s in before - now)
    return enter + leave


def summarize_portfolio(p: pd.DataFrame) -> dict:
    """Annualised gross and net spread and long-only excess, with block-bootstrap intervals for the net figures."""
    spread = p["top"] - p["bottom"]
    excess = p["top"] - p["universe"]
    cost_ls = (p["cost_top"] + p["cost_bottom"]).fillna(0)
    cost_lo = p["cost_top"].fillna(0)
    out = {"spread_gross": spread.mean() * ANNUAL, "excess_gross": excess.mean() * ANNUAL,
           "turnover": p["turnover"].mean(), "cost_long_only": cost_lo.mean() * ANNUAL}
    for name, series in (("spread_net", spread - cost_ls), ("excess_net", excess - cost_lo)):
        est, lo, hi = block_bootstrap_ci(series)
        out[name], out[name + "_lo"], out[name + "_hi"] = est * ANNUAL, lo * ANNUAL, hi * ANNUAL
    # Sharpe of overlapping 5-day returns (one weekly cohort), not of the five staggered portfolios combined
    out["excess_net_sharpe_cohort"] = (excess - cost_lo).mean() / ((excess - cost_lo).std() + 1e-12) * np.sqrt(ANNUAL)
    return out
