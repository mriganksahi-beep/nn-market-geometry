"""Live paper trading: calendar, decisions as in the research, an append-only log, and the return arithmetic."""
import numpy as np
import pandas as pd
import pytest

from nmg import live, portfolio, tensors, trading9 as t9, universe


def test_week_ends_wait_for_the_week_to_finish():
    s = pd.bdate_range("2026-11-02", "2026-11-20")                      # three full weeks, Mon-Fri
    assert list(live.week_end_sessions(s, pd.Timestamp("2026-11-20"))) == [pd.Timestamp("2026-11-06"), pd.Timestamp("2026-11-13")]
    assert pd.Timestamp("2026-11-20") in live.week_end_sessions(s, pd.Timestamp("2026-11-23"))
    assert pd.Timestamp("2026-11-20") in live.week_end_sessions(s, pd.Timestamp("2026-11-21"))     # a Saturday run counts the week
    muhurat = s.append(pd.DatetimeIndex([pd.Timestamp("2026-11-22")]))                           # a Sunday session never ends a week
    assert pd.Timestamp("2026-11-22") not in live.week_end_sessions(muhurat, pd.Timestamp("2026-11-24"))
    holiday = s.drop(pd.Timestamp("2026-11-13"))                         # Friday holiday: Thursday ends the week
    assert pd.Timestamp("2026-11-12") in live.week_end_sessions(holiday, pd.Timestamp("2026-11-23"))


@pytest.fixture(scope="module")
def market():
    prices, spells, _ = universe.make_synthetic_ohlc(n_stocks=150, start="2010-01-01", end="2013-12-31")
    panel = universe.build_top_n_panel(prices[universe.PRICE_COLS], spells, "2011-01-01", "2013-06-28", top_n=120, horizons=(5,))
    dd = tensors.attach_ids(tensors.pack_panel(panel, tensors.add_inputs_and_target(panel, "fwd_5")), panel)
    cost = portfolio.liquidity_cost(dd, dd.pack(panel["tv126"].to_numpy()))
    rng = np.random.default_rng(0)
    score = np.where(dd.exists, rng.normal(size=dd.exists.shape), np.nan).astype("float32")
    close = prices.pivot_table(index="date", columns="stock_id", values="adj_close")
    return dd, cost, score, close


def test_first_decision_matches_the_research_rule(market):
    dd, cost, score, _ = market
    d = 300
    for rule in (t9.REFERENCE, live.RULE_23):
        m = dd.exists[d]
        book = {s for s, _, _ in live.decide(rule, dd.ids[d][m], score[d, m], cost[d, m], None)}
        ids = dd.ids[d][m]
        order = list(ids[np.argsort(-score[d, m], kind="stable")])
        k = max(1, int(round(len(order) * rule["enter"])))
        if rule["enter_mult"] == 1:
            assert book == set(order[:k])
        assert len(book) == k


def test_held_names_are_kept_inside_the_band(market):
    dd, cost, score, _ = market
    d = 300
    m = dd.exists[d]
    ids = dd.ids[d][m]
    order = list(ids[np.argsort(-score[d, m], kind="stable")])
    held = set(order[25:28])                                             # inside the top 30% of 120 (36 places)
    book = {s for s, _, _ in live.decide(t9.REFERENCE, ids, score[d, m], cost[d, m], held)}
    assert held <= book


def test_log_is_append_only_and_has_no_backfill(market):
    dd, cost, score, _ = market
    books = [dict(name="a", signal="s", rule=t9.REFERENCE, title="A")]
    wk = live.week_end_sessions(dd.sessions, dd.sessions[-1] + pd.Timedelta(days=7))
    start = wk[-3]
    rows = live.new_decisions(books, pd.DataFrame(columns=live.DECISION_COLS), wk, dd, {"s": score}, cost, {}, start)
    dec = live.append_decisions(pd.DataFrame(columns=live.DECISION_COLS), rows)
    assert sorted(dec["signal_date"].unique()) == [w.date().isoformat() for w in wk[-3:]]
    again = live.new_decisions(books, dec, wk, dd, {"s": score}, cost, {}, start)
    assert again == []                                                    # re-running the same week adds nothing
    with pytest.raises(RuntimeError):
        live.append_decisions(dec, rows[:1])                              # a past decision can never be rewritten
    h = live.ledger_hash(dec)
    assert h == live.ledger_hash(dec.sample(frac=1, random_state=0))      # order-independent fingerprint


def test_performance_arithmetic():
    sess = pd.bdate_range("2026-01-05", periods=15)
    close = pd.DataFrame({"A": np.linspace(100, 114, 15), "B": 100.0, "C": 100.0}, index=sess)
    dec = pd.DataFrame([dict(book="x", signal_date="2026-01-09", stock_id="A", symbol="A", position_pct=0.0, cost_per_side=0.001, entered=True),
                        dict(book="x", signal_date="2026-01-16", stock_id="B", symbol="B", position_pct=0.0, cost_per_side=0.002, entered=True)])
    uni = {pd.Timestamp("2026-01-09"): ["A", "B"], pd.Timestamp("2026-01-16"): ["A", "B"]}
    p = live.performance(dec, close, uni, sess)
    first = p.iloc[0]
    assert first["start"] == pd.Timestamp("2026-01-12") and first["end"] == pd.Timestamp("2026-01-19") and first["status"] == "closed"
    assert first["gross"] == pytest.approx(close.at[sess[10], "A"] / close.at[sess[5], "A"] - 1)
    assert first["cost"] == pytest.approx(0.001)                          # the first purchase pays
    second = p.iloc[1]
    assert second["status"] == "open" and second["cost"] == pytest.approx(0.002 + 0.001)    # buy B, sell A
    assert second["gross"] == pytest.approx(0.0)
    s = live.summary(p, [dict(name="x", title="X")])
    assert s.loc[0, "weeks"] == 2


def test_fingerprint_survives_a_round_trip_through_csv(tmp_path, market):
    dd, cost, score, _ = market
    books = [dict(name="a", signal="s", rule=t9.REFERENCE, title="A")]
    wk = live.week_end_sessions(dd.sessions, dd.sessions[-1] + pd.Timedelta(days=7))
    dec = live.append_decisions(pd.DataFrame(columns=live.DECISION_COLS),
                                live.new_decisions(books, pd.DataFrame(columns=live.DECISION_COLS), wk, dd, {"s": score}, cost, {}, wk[-2]))
    dec.to_csv(tmp_path / "d.csv", index=False)
    assert live.ledger_hash(pd.read_csv(tmp_path / "d.csv")) == live.ledger_hash(dec)
    edited = pd.read_csv(tmp_path / "d.csv")
    edited.loc[0, "stock_id"] = "XXXX"
    assert live.ledger_hash(edited) != live.ledger_hash(dec)


def test_no_backfill_for_a_book_added_later_and_one_decision_per_week(market):
    dd, cost, score, _ = market
    wk = live.week_end_sessions(dd.sessions, dd.sessions[-1] + pd.Timedelta(days=7))
    a = [dict(name="a", signal="s", rule=t9.REFERENCE, title="A")]
    dec = live.append_decisions(pd.DataFrame(columns=live.DECISION_COLS),
                                live.new_decisions(a, pd.DataFrame(columns=live.DECISION_COLS), wk[:-5], dd, {"s": score}, cost, {}, wk[-12]))
    both = a + [dict(name="b", signal="s", rule=t9.REFERENCE, title="B")]
    rows = live.new_decisions(both, dec, wk, dd, {"s": score}, cost, {}, wk[-12])
    b_days = sorted({r["signal_date"] for r in rows if r["book"] == "b"})
    assert b_days == [wk[-1].date().isoformat()]                       # the new book starts at the latest week only
    # a week already decided is never decided again, even if its last session later changes (a late file)
    moved = pd.DatetimeIndex([d - pd.Timedelta(days=1) if d == wk[-6] else d for d in wk])
    assert all(r["signal_date"] != (wk[-6] - pd.Timedelta(days=1)).date().isoformat()
               for r in live.new_decisions(a, dec, moved, dd, {"s": score}, cost, {}, wk[-12]))


def test_missing_scores_raise_instead_of_skipping(market):
    dd, cost, score, _ = market
    wk = live.week_end_sessions(dd.sessions, dd.sessions[-1] + pd.Timedelta(days=7))
    blank = np.full_like(score, np.nan)
    with pytest.raises(RuntimeError):
        live.new_decisions([dict(name="a", signal="s", rule=t9.REFERENCE, title="A")], pd.DataFrame(columns=live.DECISION_COLS),
                           wk, dd, {"s": blank}, cost, {}, wk[-1])


def test_paired_difference():
    perf = pd.DataFrame([dict(book=b, signal_date=d, status="closed", net=n) for d in range(30)
                         for b, n in (("a", 0.002 + 0.001 * np.sin(d)), ("b", 0.001 * np.sin(d)))])
    r = live.paired(perf, "a", "b")
    assert r["weeks"] == 30 and abs(r["diff"] - 0.002 * 52) < 1e-9 and r["ci_low"] <= r["diff"] <= r["ci_high"]


def test_chained_weekly_decisions_reproduce_the_research_rule(market):
    """One staggered book of ``trading9.rule_portfolios`` (every fifth day) equals chained ``live.decide``."""
    dd, cost, score, _ = market
    from nmg import universe as u
    days = np.arange(300, 400)
    fwd = np.where(dd.exists, np.nan_to_num(dd.Y), np.nan)                 # any finite per-stock outcome identifies the book
    for rule in (t9.REFERENCE, live.RULE_23):
        p = t9.rule_portfolios(dd, score, fwd, cost, days, rule).iloc[::5]
        held = None
        for j, d in enumerate(days[::5]):
            ok = dd.exists[d] & np.isfinite(fwd[d])
            book = live.decide(rule, dd.ids[d][ok], score[d, ok], cost[d, ok], held)
            held = {s for s, _, _ in book}
            slot = dict(zip(dd.ids[d], range(dd.nmax)))
            assert np.isclose(np.mean([fwd[d, slot[s]] for s in held]), p["top"].iloc[j]), (rule, j)


def test_first_run_before_any_execution_writes_a_page(tmp_path, market):
    """A Saturday first run: decisions recorded, nothing executed yet; every output must still be written."""
    dd, cost, score, close = market
    books = [dict(name="frozen", signal="s", rule=live.RULE_23, title="F"), dict(name="stack-buffer", signal="s", rule=t9.REFERENCE, title="B")]
    last = dd.sessions[-1]
    wk = live.week_end_sessions(dd.sessions, last + pd.Timedelta(days=1 + (4 - last.dayofweek) % 7))
    dec = live.append_decisions(pd.DataFrame(columns=live.DECISION_COLS),
                                live.new_decisions(books, pd.DataFrame(columns=live.DECISION_COLS), wk, dd, {"s": score}, cost, {}, wk[-1]))
    perf = live.performance(dec, close.loc[:last], {wk[-1]: list(dd.ids[-1][dd.exists[-1]])}, close.loc[:last].index)
    assert (perf["status"] == "awaiting execution").all()
    live.write_tracker(str(tmp_path), books, perf, live.summary(perf, books), dec, last, "first run")
    assert "not started" in (tmp_path / "README.md").read_text() and (tmp_path / "performance.png").exists()
