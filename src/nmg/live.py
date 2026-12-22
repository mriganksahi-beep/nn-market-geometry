"""Live paper trading: the frozen strategy and its closest alternatives trade on paper, week by week, from the first run.

Rules, which mirror the research exactly where they can:

- **Timing.** A decision is made at the close of the last session of each week, with the information available then.
  It is executed at the close of the next session (as in every lesson: signal at the close of day t, entry at the close
  of t+1). Each position is held until the next weekly decision is executed.
- **Books.** Each idea is a book: a signal and a trading rule. A book holds equal weights in its stocks.
- **Costs.** Each purchase and each sale pays the stock's cost per side for its liquidity, as in every lesson; the very
  first purchase of a book pays too.
- **Benchmark.** The equal-weighted average of the day's top-200 universe, held over the same period.
- **Honesty.** The record starts on the first run (no backfill). The decision log is append-only: every run checks that
  past decisions are unchanged before adding new ones. Results are recomputed from the log and the prices each week.

Adding an idea later means adding one entry to ``BOOKS``; it starts trading from the next run.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

from imvf.research.costs import cost_per_side

from nmg.trading9 import REFERENCE, _pick

RULE_23 = dict(enter=0.05, keep=0.50, keep_extra=0.20, enter_mult=0.50)      # frozen 21 December 2026 (final_freeze)

BOOKS = [
    dict(name="frozen", signal="stack", rule=RULE_23,
         title="Frozen strategy: the stack, traded with the learned no-trade band"),
    dict(name="stack-buffer", signal="stack", rule=REFERENCE,
         title="The stack, traded with the simple buffer"),
    dict(name="k2", signal="K2", rule=REFERENCE,
         title="Cost-aware final layer (K2), traded with the simple buffer"),
    dict(name="checklist", signal="ridge-10", rule=REFERENCE,
         title="Benchmark idea: the ten-factor checklist, traded with the simple buffer"),
]

DECISION_COLS = ["book", "signal_date", "stock_id", "symbol", "position_pct", "cost_per_side", "entered", "recorded_on"]


# ---------------------------------------------------------------------------------------------------------------------
# calendar
# ---------------------------------------------------------------------------------------------------------------------
def week_end_sessions(sessions: pd.DatetimeIndex, today: pd.Timestamp) -> pd.DatetimeIndex:
    """The last weekday session of each completed week.

    A week is complete once a session of a later week is in the data, or, for the latest week in the data, once
    ``today`` is past that week's Friday (a run on Saturday or Sunday records the week just ended). Weekend sessions
    (such as the Diwali muhurat hour) never end a week: they are thin and not a normal close."""
    s = pd.DatetimeIndex(sessions).sort_values()
    s = s[s.dayofweek < 5]
    if not len(s):
        return s
    iso = s.isocalendar()
    wk = iso.year.to_numpy() * 100 + iso.week.to_numpy()
    last = np.r_[wk[1:] != wk[:-1], False]
    friday = s[-1] + pd.Timedelta(days=4 - s[-1].dayofweek)
    if pd.Timestamp(today).normalize() > friday:
        last[-1] = True
    return s[last]


def iso_week(day) -> int:
    c = pd.Timestamp(day).isocalendar()
    return c.year * 100 + c.week


def next_session(sessions: pd.DatetimeIndex, day: pd.Timestamp):
    """The session after ``day``, or None if it is not in the data yet."""
    i = pd.DatetimeIndex(sessions).searchsorted(pd.Timestamp(day), side="right")
    return sessions[i] if i < len(sessions) else None


# ---------------------------------------------------------------------------------------------------------------------
# decisions
# ---------------------------------------------------------------------------------------------------------------------
def decide(rule: dict, ids: np.ndarray, score: np.ndarray, cost: np.ndarray, held: set | None) -> list[tuple[str, float, float]]:
    """The book after one weekly decision: [(stock_id, position_pct, cost_per_side)], as ``trading9.rule_portfolios``
    picks a book (``held`` = the book before the decision, None for the first)."""
    ok = np.isfinite(score)
    ids, score, cost = ids[ok], score[ok], cost[ok]
    order = np.argsort(-score, kind="stable")
    ids_o, cost_o = list(ids[order]), cost[order]
    n = len(ids_o)
    k = max(1, int(round(n * rule["enter"])))
    top_cost = np.nanmax(cost_o)
    exp = cost_o >= top_cost - 1e-12
    keep_n = {s: int(round(n * (rule["keep"] + (rule["keep_extra"] if e else 0.0)))) for s, e in zip(ids_o, exp)}
    strict = max(1, int(round(k * rule["enter_mult"]))) if rule["enter_mult"] < 1 else n
    enter_n = {s: (strict if e else n) for s, e in zip(ids_o, exp)}
    allow = {s: True for s in ids_o}
    book = _pick(ids_o, held, k, keep_n, allow, n, enter_n)
    pos = {s: i for i, s in enumerate(ids_o)}
    c = dict(zip(ids_o, cost_o))
    return sorted([(s, pos[s] / n, float(c[s])) for s in book], key=lambda x: x[1])


def ledger_hash(decisions: pd.DataFrame) -> str:
    """Fingerprint of the decision log (used to prove past decisions were not edited). Canonical: the same log gives the
    same fingerprint whether it is in memory or read back from CSV (numbers to six decimals, flags as 0/1)."""
    d = pd.DataFrame({"book": decisions["book"].astype(str), "signal_date": decisions["signal_date"].astype(str),
                      "stock_id": decisions["stock_id"].astype(str), "symbol": decisions["symbol"].astype(str),
                      "position_pct": [f"{float(x):.6f}" for x in decisions["position_pct"]],
                      "cost_per_side": [f"{float(x):.6f}" for x in decisions["cost_per_side"]],
                      "entered": [str(int(str(x) in ("True", "1", "true"))) for x in decisions["entered"]],
                      "recorded_on": decisions["recorded_on"].astype(str) if "recorded_on" in decisions else ""})
    d = d.sort_values(["book", "signal_date", "stock_id"])
    return hashlib.sha1(d.to_csv(index=False).encode()).hexdigest()[:12]


def append_decisions(old: pd.DataFrame, new_rows: list[dict]) -> pd.DataFrame:
    """Append new decisions; refuse to touch an existing (book, signal_date)."""
    new = pd.DataFrame(new_rows, columns=DECISION_COLS)
    if len(old) and len(new):
        clash = new.merge(old[["book", "signal_date"]].drop_duplicates(), on=["book", "signal_date"])
        if len(clash):
            raise RuntimeError(f"refusing to rewrite past decisions: {clash[['book', 'signal_date']].drop_duplicates().values.tolist()}")
    return pd.concat([old, new], ignore_index=True) if len(old) else new


def new_decisions(books: list[dict], decisions: pd.DataFrame, week_ends: pd.DatetimeIndex, dd, scores: dict, cost: np.ndarray,
                  symbols: dict, start: pd.Timestamp, recorded_on=None) -> list[dict]:
    """Decisions for every book and every completed week not yet in the log, from ``start`` on.

    - No backfill: the log starts at ``start`` (the first run's latest completed week), and a book added later starts
      at the latest completed week of the run that first sees it.
    - One decision per book per calendar week: if a week's last session changes after it was decided (a late file),
      the week is not decided again.
    - A week missed by an earlier run is caught up from data up to that week's close only, and is visibly marked by its
      ``recorded_on`` date being later than its execution.
    """
    recorded_on = (pd.Timestamp(recorded_on) if recorded_on is not None else pd.Timestamp.now()).date().isoformat()
    rows = []
    sess = {d: i for i, d in enumerate(dd.sessions)}
    for b in books:
        mine = decisions[decisions["book"] == b["name"]] if len(decisions) else pd.DataFrame(columns=DECISION_COLS)
        done_days = set(pd.to_datetime(mine["signal_date"]))
        done_weeks = {iso_week(d) for d in done_days}
        if done_days:
            first = max(done_days)
        elif len(decisions):                         # a book added after the start: no backfill
            first = max([d for d in week_ends if d >= start], default=start)
        else:
            first = start
        held = None
        if len(mine):
            held = set(mine.loc[pd.to_datetime(mine["signal_date"]) == max(done_days), "stock_id"])
        for day in week_ends:
            if day < first or day in done_days or iso_week(day) in done_weeks:
                continue
            if day not in sess:
                raise RuntimeError(f"{day:%Y-%m-%d} is not a session of the data")
            d = sess[day]
            m = dd.exists[d]
            sc = scores[b["signal"]][d, m]
            if not np.isfinite(sc).any():
                raise RuntimeError(f"no {b['signal']} scores on {day:%Y-%m-%d} for book {b['name']}: refusing to skip a week silently")
            book = decide(b["rule"], dd.ids[d][m], sc, cost[d, m], held)
            for s_, p, c in book:
                rows.append(dict(book=b["name"], signal_date=day.date().isoformat(), stock_id=s_, symbol=symbols.get(s_, s_),
                                 position_pct=round(p, 4), cost_per_side=c, entered=held is None or s_ not in held,
                                 recorded_on=recorded_on))
            held = {s_ for s_, _, _ in book}
            done_days.add(day)
            done_weeks.add(iso_week(day))
    return rows


def paired(perf: pd.DataFrame, a: str, b: str, block: int = 4, n_boot: int = 2000, seed: int = 0) -> dict:
    """Weekly paired difference in net return, book a − book b, over the closed periods both have: mean per week,
    annualised (×52), with a circular block-bootstrap 95% interval (blocks of ``block`` weeks)."""
    if not len(perf) or "net" not in perf:
        return dict(weeks=0, diff=np.nan, ci_low=np.nan, ci_high=np.nan)
    pa = perf[(perf["book"] == a) & (perf["status"] == "closed")].set_index("signal_date")["net"]
    pb = perf[(perf["book"] == b) & (perf["status"] == "closed")].set_index("signal_date")["net"]
    x = (pa - pb).dropna().to_numpy()
    n = len(x)
    if n < 2:
        return dict(weeks=n, diff=np.nan, ci_low=np.nan, ci_high=np.nan)
    rng = np.random.default_rng(seed)
    ext = np.concatenate([x, x[:block]])
    means = [np.concatenate([ext[t:t + block] for t in rng.integers(0, n, int(np.ceil(n / block)))])[:n].mean() for _ in range(n_boot)]
    lo, hi = np.quantile(means, [0.025, 0.975])
    return dict(weeks=n, diff=x.mean() * 52, ci_low=lo * 52, ci_high=hi * 52)


# ---------------------------------------------------------------------------------------------------------------------
# performance, recomputed from the log and the prices
# ---------------------------------------------------------------------------------------------------------------------
def performance(decisions: pd.DataFrame, close: pd.DataFrame, universe: dict, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per book and holding period: from the execution of one weekly decision to the execution of the next
    (the last period is marked to the latest close and flagged open).

    ``close``: adjusted closes, sessions × stock_id (a stock that stops trading keeps its last price: cash).
    ``universe``: signal date -> list of the day's universe stock ids (the benchmark's holdings)."""
    px = close.sort_index().ffill()
    out = []
    mid = cost_per_side("mid")
    for book, g in decisions.groupby("book"):
        days = sorted(pd.to_datetime(g["signal_date"].unique()))
        prev_hold, prev_cost = set(), {}
        for i, day in enumerate(days):
            hold_df = g[pd.to_datetime(g["signal_date"]) == day]
            hold = set(hold_df["stock_id"])
            c_now = dict(zip(hold_df["stock_id"], hold_df["cost_per_side"]))
            e0 = next_session(sessions, day)
            if e0 is None:
                out.append(dict(book=book, signal_date=day, start=pd.NaT, end=pd.NaT, status="awaiting execution", names=len(hold)))
                prev_hold, prev_cost = hold, c_now
                continue
            k = max(len(hold), 1)
            cost = (sum(c_now[s] for s in hold - prev_hold) + sum(prev_cost.get(s, mid) for s in prev_hold - hold)) / k
            e1 = next_session(sessions, days[i + 1]) if i + 1 < len(days) else None
            status = "closed" if e1 is not None else "open"
            end = e1 if e1 is not None else px.index[-1]
            r = lambda ids: float(np.nanmean([px.at[end, s] / px.at[e0, s] - 1 for s in ids if s in px.columns
                                              and np.isfinite(px.at[e0, s]) and np.isfinite(px.at[end, s])]))
            gross = r(hold) if end > e0 else 0.0
            bench = r(universe.get(day, [])) if end > e0 else 0.0
            out.append(dict(book=book, signal_date=day, start=e0, end=end, status=status, names=len(hold),
                            turnover=len(hold - prev_hold) / k, gross=gross, cost=cost, net=gross - cost, universe=bench,
                            excess=gross - cost - bench))
            prev_hold, prev_cost = hold, c_now
    return pd.DataFrame(out)


def summary(perf: pd.DataFrame, books: list[dict]) -> pd.DataFrame:
    """Cumulative results per book (compounded period returns; open period included, marked to market)."""
    rows = []
    for b in books:
        p = perf[(perf["book"] == b["name"]) & perf["start"].notna()]
        if not len(p):
            rows.append(dict(book=b["name"], title=b["title"], weeks=0))
            continue
        net = (1 + p["net"]).prod() - 1
        uni = (1 + p["universe"]).prod() - 1
        path = (1 + p["net"]).cumprod() / (1 + p["universe"]).cumprod()
        rows.append(dict(book=b["name"], title=b["title"], since=p["start"].min().date(), weeks=len(p),
                         net_return=net, universe_return=uni, excess=(1 + net) / (1 + uni) - 1,
                         worst_relative_drawdown=float((path / path.cummax() - 1).min()),
                         weeks_beating_universe=f"{int((p['excess'] > 0).sum())}/{len(p)}",
                         avg_turnover=float(p["turnover"].iloc[1:].mean()) if len(p) > 1 else np.nan,
                         total_costs=float(p["cost"].sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# the tracker page
# ---------------------------------------------------------------------------------------------------------------------
def write_tracker(path_dir: str, books: list[dict], perf: pd.DataFrame, summ: pd.DataFrame, decisions: pd.DataFrame,
                  data_end: pd.Timestamp, run_note: str, membership_as_of=None) -> None:
    """live/README.md and live/performance.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(path_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    palette = ["#1f4e79", "#c55a11", "#548235", "#7f7f7f"]
    for b, col in zip(books, palette * 3):
        p = perf[(perf["book"] == b["name"]) & perf["start"].notna()]
        if len(p):
            rel = ((1 + p["net"]).cumprod() / (1 + p["universe"]).cumprod() - 1) * 100
            x = [p["start"].iloc[0]] + list(p["end"])                  # each line starts at zero on its first trade
            ax.plot(x, [0.0] + list(rel), label=b["name"], color=col, linewidth=2 if b["name"] == "frozen" else 1.3)
    ax.axhline(0, color="#999999", linewidth=0.8)
    import matplotlib.dates as mdates
    loc = mdates.AutoDateLocator(minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.set_ylabel("cumulative return over the universe, after costs (%)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(path_dir, "performance.png"))
    plt.close(fig)

    pct = lambda x: "" if pd.isna(x) else f"{x * 100:+.1f}%"
    start_note = "The log only ever grows: no decision is changed after it is recorded. "
    if len(decisions):
        first_week = pd.Timestamp(decisions["signal_date"].min())
        first_rec = pd.Timestamp(decisions["recorded_on"].min())
        start_note = (f"The record begins with the week ending {first_week:%d %B %Y}, the first week after the data used in the "
                      f"holdout test. Weeks that ended before the weekly updates began on {first_rec:%d %B %Y} were reconstructed "
                      "on that day, with the frozen models and data up to each week's close only, and are marked below; from "
                      "then on each week is recorded before its trades are executed. Every decision uses only data up to its "
                      "week's close, and the log only ever grows: no decision is changed after it is recorded. ")
    lines = ["# Live paper trading", "",
             f"*Updated {pd.Timestamp.now():%d %B %Y} with data to {pd.Timestamp(data_end):%d %B %Y}. {run_note}*", "",
             "The strategy tested on the 2024–2026 holdout in [the working paper](../README.md), and its three closest "
             "alternatives, trade on paper here week by week. Each week the models rank the 200 most traded Nifty 500 stocks using only what was known at that "
             "week's last close; each paper portfolio (a *book*) buys or sells at the next session's close and pays "
             "modelled trading costs. The *universe* below is the equal-weighted average of those 200 stocks. "
             + start_note +
             "Each update records a fingerprint of the log, and the commit history shows when every entry was published.", "",
             "![Cumulative return over the universe](performance.png)", "",
             "| Book | Since | Weeks | Return after costs | Universe | Over the universe | Weeks ahead | Worst relative fall | Costs paid |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in summ.itertuples():
        if getattr(r, "weeks", 0) == 0:
            lines.append(f"| {r.title} | not started | 0 | | | | | | |")
            continue
        lines.append(f"| {r.title} | {r.since} | {r.weeks} | {pct(r.net_return)} | {pct(r.universe_return)} | **{pct(r.excess)}** | "
                     f"{r.weeks_beating_universe} | {pct(r.worst_relative_drawdown)} | {r.total_costs * 100:.1f}% |")
    late = decisions.groupby(["book", "signal_date"])["recorded_on"].first().reset_index() if len(decisions) else pd.DataFrame()
    if len(late):
        ex = perf.assign(signal_date=pd.to_datetime(perf["signal_date"]).dt.strftime("%Y-%m-%d"))[["book", "signal_date", "start"]]
        late = late.merge(ex, on=["book", "signal_date"], how="left")
        late = late[late["start"].notna() & (pd.to_datetime(late["recorded_on"]) > pd.to_datetime(late["start"]))]
    if len(late):
        first_rec = decisions["recorded_on"].min()
        recon = sorted(late.loc[late["recorded_on"] == first_rec, "signal_date"].unique())
        caught = sorted(late.loc[late["recorded_on"] != first_rec, "signal_date"].unique())
        if recon:
            lines += ["", f"*Reconstructed: {len(recon)} week(s) ({', '.join(recon)}) ended before the weekly updates began "
                      f"and were recorded on {pd.Timestamp(first_rec):%d %B %Y}, after their trades would have been executed. "
                      "They use the frozen models and data up to each week's close only, but they were not recorded in advance.*"]
        if caught:
            lines += ["", f"*Recorded late: {len(caught)} week(s) ({', '.join(caught)}) were missed by an update and recorded "
                      "after their execution date, from data up to that week's close only; `recorded_on` in the log shows when.*"]
    comps = [("frozen", "stack-buffer", "Does the learned no-trade band beat the simple buffer? (the holdout's F3)"),
             ("k2", "stack-buffer", "Does the cost-aware layer beat the simple buffer? (the holdout's S1)")]
    rows_c = []
    for a, b, q in comps:
        r = paired(perf, a, b)
        if r["weeks"] >= 8:
            rows_c.append(f"| {q} | {r['weeks']} | {r['diff'] * 100:+.1f}% | {r['ci_low'] * 100:+.1f}% to {r['ci_high'] * 100:+.1f}% |")
        elif r["weeks"] >= 1:
            rows_c.append(f"| {q} | {r['weeks']} | {r['diff'] * 100:+.1f}% | too early (a range is shown from 8 weeks) |")
    if rows_c:
        lines += ["", "**The questions the holdout left open**, answered week by week (difference in return after costs, "
                  "annualised; the range is a 95% interval):", "",
                  "| Question | Weeks | Difference a year | Range |", "|---|---|---|---|"] + rows_c
    lines += ["", "A few weeks of results say almost nothing. The research's own estimate is that even three years give only "
              "about an even chance of telling a real trading edge of this size apart from luck, and that four years or more "
              "are needed for a firm answer. The point of this page is that the evidence accumulates honestly, week after week.", "", "## Current books", ""]
    for b in books:
        d = decisions[decisions["book"] == b["name"]]
        if not len(d):
            continue
        last = d["signal_date"].max()
        h = d[d["signal_date"] == last].sort_values("position_pct")
        names = ", ".join(f"{s}{' (new)' if e else ''}" for s, e in zip(h["symbol"], h["entered"]))
        lines.append(f"**{b['title']}** (decided at the close of {last}): {names}")
        lines.append("")
    lines += ["## How it works", "",
              "- **Books.** `frozen` is the specification tested on the 2024–2026 holdout: the stack of three networks, "
              "holding about ten stocks with a wide band to avoid needless trading. `stack-buffer` holds about twenty with the "
              "simple buffer; `k2` uses the final layer retrained on returns after costs; `checklist` is the classic "
              "ten-factor model, the benchmark idea.",
              "- **Models.** Retrained once a year, on the first run of January, by exactly the recipe of the research, on "
              "data before that year's validation block.",
              "- **Data.** Official NSE daily files, downloaded and adjusted each week by the "
              "[data layer](https://github.com/mriganksahi-beep/india-ml-vs-factors)"
              + (f"; the Nifty 500 membership is as of {membership_as_of}, carried forward between the index's twice-yearly reviews." if membership_as_of else "."),
              "- **Files.** `data/decisions.csv` (every weekly book, append-only), `data/performance.csv` (each holding "
              "period), `data/runs.csv` (each weekly update, with a fingerprint of the decision log).", ""]
    with open(os.path.join(path_dir, "README.md"), "w") as fh:
        fh.write("\n".join(lines))
