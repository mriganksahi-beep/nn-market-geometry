"""Lesson 9: the generalised trading rule reproduces lesson 4b's buffer exactly; the filter, the band choice and the
smooth book behave as specified."""
import numpy as np
import pandas as pd
import pytest
import torch

from nmg import portfolio, tensors, trading, trading9 as t9, universe


@pytest.fixture(scope="module")
def market():
    prices, spells, _ = universe.make_synthetic_ohlc(n_stocks=150, start="2010-01-01", end="2013-12-31")
    panel = universe.build_top_n_panel(prices[universe.PRICE_COLS], spells, "2011-01-01", "2013-06-28", top_n=120, horizons=(5,))
    dd = tensors.attach_ids(tensors.pack_panel(panel, tensors.add_inputs_and_target(panel, "fwd_5")), panel)
    fwd = dd.pack(panel["fwd_5"].to_numpy())
    cost = portfolio.liquidity_cost(dd, dd.pack(panel["tv126"].to_numpy()))
    rng = np.random.default_rng(0)
    score = np.where(dd.exists, 0.3 * np.nan_to_num(dd.Y) + rng.normal(size=dd.Y.shape), np.nan).astype("float32")
    days = np.arange(200, dd.D - 10)
    return dd, fwd, cost, score, days


def test_reference_rule_reproduces_lesson_4b(market):
    dd, fwd, cost, score, days = market
    a = trading.buffered_portfolios(dd, score, fwd, cost, days)
    b = t9.rule_portfolios(dd, score, fwd, cost, days, t9.REFERENCE)
    pd.testing.assert_frame_equal(a, b[a.columns])
    assert t9.REFERENCE in t9.GRID and len(t9.GRID) == 72


def test_filter_only_blocks_buying(market):
    dd, fwd, cost, score, days = market
    ok = np.ones(dd.exists.shape, bool)
    p0 = t9.rule_portfolios(dd, score, fwd, cost, days)
    pd.testing.assert_frame_equal(p0, t9.rule_portfolios(dd, score, fwd, cost, days, entry_ok=ok))
    ok[:] = False                                         # nothing may be bought: books stay empty
    p1 = t9.rule_portfolios(dd, score, fwd, cost, days, entry_ok=ok)
    assert (p1["names"] == 0).all()
    u = np.where(dd.exists, np.random.default_rng(5).random(dd.exists.shape), np.nan)
    p2 = t9.rule_portfolios(dd, score, fwd, cost, days, entry_ok=t9.confident(u, dd.exists))
    assert (p2["names"] == p0["names"]).all()             # blocked names' places go to the next eligible names


def test_rules_change_turnover_in_the_expected_direction(market):
    dd, fwd, cost, score, days = market
    tight = t9.rule_portfolios(dd, score, fwd, cost, days, dict(t9.REFERENCE, keep=0.10))
    loose = t9.rule_portfolios(dd, score, fwd, cost, days, dict(t9.REFERENCE, keep=0.50))
    assert loose["turnover"].mean() < tight["turnover"].mean()
    big = t9.rule_portfolios(dd, score, fwd, cost, days, dict(t9.REFERENCE, enter=0.15))
    assert big["names"].mean() > tight["names"].mean()
    strict = t9.rule_portfolios(dd, score, fwd, cost, days, dict(t9.REFERENCE, enter_mult=0.5))
    assert (strict["names"] == tight["names"]).all()


def test_confident_marks_the_most_uncertain_third(market):
    dd = market[0]
    u = np.where(dd.exists, np.random.default_rng(1).random(dd.exists.shape), np.nan)
    ok = t9.confident(u, dd.exists)
    d = 250
    n = dd.exists[d].sum()
    assert abs((~ok[d] & dd.exists[d]).sum() - n / 3) <= 1
    worst = np.nanargmax(u[d])
    assert not ok[d, worst]


def test_disagreement_is_zero_when_networks_agree(market):
    dd = market[0]
    s = np.where(dd.exists, np.random.default_rng(2).normal(size=dd.exists.shape), np.nan)
    u = t9.disagreement({0: s, 1: 2 * s + 1}, dd.exists)
    assert np.nanmax(u) < 1e-6


def test_band_choice_uses_earlier_years_only():
    idx = pd.bdate_range("2016-01-01", "2018-12-31")
    rng = np.random.default_rng(3)
    def run(boost16, boost17):
        top = rng.normal(0, 0.01, len(idx)) + np.where(idx.year == 2016, boost16, 0) + np.where(idx.year == 2017, boost17, 0)
        return pd.DataFrame({"top": top, "universe": 0.0, "cost_top": 0.0}, index=idx)
    runs = [run(0.0, 0.0) for _ in range(72)]
    runs[5] = run(0.01, -0.05)                              # best in 2016, terrible in 2017
    stitched, picks = t9.learn_band(runs, [2016, 2017, 2018])
    assert picks.set_index("test_year").loc[2017, "rule"] == 5
    assert picks.set_index("test_year").loc[2018, "rule"] != 5
    assert stitched.index.min().year == 2017


def test_previous_slots_follow_the_stock(market):
    dd = market[0]
    prev = t9.previous_slots(dd)
    d = 300
    for j in np.flatnonzero(dd.exists[d])[:20]:
        if prev[d, j] >= 0:
            assert dd.ids[d - 5, prev[d, j]] == dd.ids[d, j]


def test_smooth_book_is_close_to_a_top_tenth_and_costs_churn(market):
    dd, fwd, cost, score, days = market
    D, N = dd.exists.shape
    prof = np.zeros((D, N, 2), "float32")
    prof[..., 0] = np.nan_to_num(score)
    head = torch.nn.Linear(2, 1)
    with torch.no_grad():
        head.weight[:] = torch.tensor([[1.0, 0.0]]); head.bias.zero_()
    exc = t9.clipped_excess(dd, fwd)
    book = t9.SmoothBook(prof, dd.exists, exc, cost, t9.previous_slots(dd))
    w = book.weights(head, torch.as_tensor([300])).detach().numpy()[0]
    top = np.argsort(-np.nan_to_num(score[300], nan=-9))[: int(round(dd.exists[300].sum() / 10))]
    assert w[top].sum() > 0.75 and abs(w.sum() - 1) < 1e-5
    free = t9.SmoothBook(prof, dd.exists, exc, np.zeros_like(cost), t9.previous_slots(dd))
    assert float(book.net(head, days[:100])) < float(free.net(head, days[:100]))


def test_fit_head_keeps_the_layer_when_it_cannot_improve(market):
    dd, fwd, cost, score, days = market
    D, N = dd.exists.shape
    prof = np.random.default_rng(4).normal(size=(D, N, 3)).astype("float32")
    book = t9.SmoothBook(prof, dd.exists, t9.clipped_excess(dd, fwd), cost, t9.previous_slots(dd))
    head0 = torch.nn.Linear(3, 1)
    head, step, hist = t9.fit_head(head0, book, days[:300], days[310:400], 0, dict(t9.HP_K2, lr=0.0, max_steps=30))
    assert step == 0
    assert all(torch.equal(a, b) for a, b in zip(head0.state_dict().values(), head.state_dict().values()))
    head, step, hist = t9.fit_head(head0, book, days[:300], days[310:400], 0, dict(t9.HP_K2, max_steps=50))
    assert max(v for _, v in hist) == dict(hist)[step]


def test_expensive_names_follow_their_own_bands():
    """_pick: an expensive name is bought only within its strict entry band and kept within its wider keep band;
    the book stays at k names, filled by the next eligible names."""
    order = [f"s{i}" for i in range(40)]
    expensive = {f"s{i}" for i in (0, 1, 2, 30)}
    k = 4
    enter_n = {s: (2 if s in expensive else 40) for s in order}        # strict: expensive only within the first 2
    keep_n = {s: (20 if s in expensive else 12) for s in order}        # wider keep band for expensive names
    allow = {s: True for s in order}
    first = t9._pick(order, None, k, keep_n, allow, 40, enter_n)
    assert first == {"s0", "s1", "s3", "s4"}                           # s2 is expensive and outside its band: skipped
    held = {"s15", "s16", "s30", "s5"}                                 # s15/16 cheap beyond 12 places; s30 beyond 20
    second = t9._pick(order, held, k, keep_n, allow, 40, enter_n)
    assert "s5" in second and not {"s15", "s16", "s30"} & second and len(second) == k
    held = {"s18", "s1"}
    order2 = order[:]
    expensive.add("s18")
    keep_n["s18"] = 20
    third = t9._pick(order2, held, k, keep_n, allow, 40, enter_n)
    assert "s18" in third and "s1" in third and len(third) == k        # expensive s18 kept inside its wider band


def test_faster_objective_matches_the_direct_one(market):
    dd, fwd, cost, score, days = market
    D, N = dd.exists.shape
    prof = np.random.default_rng(6).normal(size=(D, N, 3)).astype("float32")
    book = t9.SmoothBook(prof, dd.exists, t9.clipped_excess(dd, fwd), cost, t9.previous_slots(dd))
    head = torch.nn.Linear(3, 1)
    d = torch.as_tensor(days[:120])
    w, w0 = book.weights(head, d), book.weights(head, d - 5)
    ps = book.prev[d]
    wp = torch.where(ps >= 0, torch.gather(w0, 1, ps.clamp(min=0)), torch.zeros_like(w))
    direct = ((w * book.R[d] * book.L[d]).sum(1) - (book.C[d] * (w - wp).abs()).sum(1)).mean()
    assert torch.allclose(direct, book.net(head, days[:120]), atol=1e-7)
