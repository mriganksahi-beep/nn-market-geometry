"""Checks on lesson 3's geometry: correct numbers, and nothing from the future."""
import numpy as np
import pandas as pd
import pytest

from nmg import geometry, universe


@pytest.fixture(scope="module")
def market():
    prices, spells, industry = universe.make_synthetic_sectors(n_stocks=80, n_sectors=6, start="2010-01-01", end="2013-12-31", seed=5)
    panel = universe.build_top_n_panel(prices, spells, "2011-01-01", "2013-06-28", top_n=40, horizons=(5,))
    ret = geometry.build_returns(prices, spells, panel["stock_id"].unique())
    return prices, spells, industry, panel, ret


def test_returns_after_a_gap_are_dropped():
    prices, spells, _ = universe.make_synthetic_sectors(n_stocks=5, n_sectors=2, end="2010-12-31", seed=1)
    gap_day = pd.Timestamp("2010-06-15")
    p = prices[~((prices["stock_id"] == "S000") & (prices["date"] == gap_day))]
    ret = geometry.build_returns(p, spells, ["S000", "S001"])
    t = ret.sessions.get_loc(gap_day)
    assert np.isnan(ret.R[t, 0]) and np.isnan(ret.R[t + 1, 0])       # missing day, and the 2-day return after it
    assert np.isfinite(ret.R[t + 2, 0]) and np.isfinite(ret.R[t + 1, 1])


def test_z5_matches_a_direct_calculation(market):
    _, _, _, _, ret = market
    t, j = 600, 3
    lo = t - geometry.BETA_WIN + 1
    r, m = ret.R[lo:t + 1, j], ret.m[lo:t + 1]
    beta = np.cov(r, m, bias=True)[0, 1] / np.var(m)
    e = ret.R[:t + 1, j] - ret.beta[:t + 1, j] * ret.m[:t + 1]
    sigma = np.std(e[t - geometry.VOL_WIN + 1:t + 1], ddof=1)
    z5 = (ret.R[t - 4:t + 1, j].sum() - beta * ret.m[t - 4:t + 1].sum()) / (sigma * np.sqrt(5))
    assert ret.beta[t, j] == pytest.approx(beta, rel=1e-9)
    assert ret.z5[t, j] == pytest.approx(z5, rel=1e-6)


def test_window_correlation_is_the_correlation_of_in_window_residuals(market):
    _, _, _, _, ret = market
    t, W, cols = 700, 250, np.arange(10)
    kept, rho = geometry.window_correlation(ret, t, W, cols)
    X, m = ret.R[t - W + 1:t + 1][:, kept], ret.m[t - W + 1:t + 1]
    resid = np.column_stack([x - (np.cov(x, m, bias=True)[0, 1] / np.var(m)) * m for x in X.T])
    assert np.allclose(rho, np.corrcoef(resid.T), atol=1e-9)


def test_neighbours_exclude_self_and_weights_sum_to_one():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(200, 30))
    rho = np.corrcoef(A.T)
    idx, w = geometry.neighbours(rho, k=5)
    assert not (idx == np.arange(30)[:, None]).any()
    assert np.allclose(w.sum(1), 1) and (w >= 0).all()
    top = np.argsort(-np.where(np.eye(30, dtype=bool), -np.inf, rho), axis=1)[:, :5]
    assert (np.sort(idx, 1) == np.sort(top, 1)).all()


def test_dislocation_is_own_move_minus_peer_move(market):
    _, _, _, panel, ret = market
    g = geometry.build_geometry(panel, ret, windows=(63, 250), verbose=False)
    for W in (63, 250):
        ok = g[f"peer_{W}"].notna()
        assert ok.mean() > 0.5
        assert np.allclose(g.loc[ok, f"disloc_{W}"], g.loc[ok, "z5"] - g.loc[ok, f"peer_{W}"])


def test_geometry_uses_nothing_from_the_future(market):
    prices, spells, _, panel, _ = market
    cut = pd.Timestamp("2012-09-03")
    later = prices["date"] >= cut
    shocked = prices.copy()
    rng = np.random.default_rng(9)
    shocked.loc[later, "ret"] = rng.normal(0, 0.05, later.sum())       # scramble every return from the cut on
    feats = lambda p: geometry.build_geometry(panel, geometry.build_returns(p, spells, panel["stock_id"].unique()),
                                              windows=(63, 250, 500, 750), verbose=False)
    a, b = feats(prices), feats(shocked)
    before = a["date"] < cut
    pd.testing.assert_frame_equal(a[before].reset_index(drop=True), b[before].reset_index(drop=True))
    assert not np.allclose(a.loc[~before, "z5"].fillna(0), b.loc[~before, "z5"].fillna(0))   # and the shock does arrive


def test_peers_recover_planted_sectors(market):
    _, _, industry, panel, ret = market
    share = geometry.same_industry_share(panel, ret, industry, [pd.Timestamp("2013-06-28")], W=250, k=5)
    assert share["same_industry_share"].iloc[0] > 3 * share["chance"].iloc[0]


def test_migration_ignores_stocks_too_young_for_the_long_window(market):
    """A recent listing can be a 3-month peer but never a 3-year one; it must not change anyone's migration."""
    prices, spells, _, _, _ = market
    young = [f"S{i:03d}" for i in range(0, 80, 8)]                      # 10 stocks that list in mid-2012
    p = prices[~(prices["stock_id"].isin(young) & (prices["date"] < "2012-07-01"))]
    panel = universe.build_top_n_panel(p, spells, "2011-01-01", "2013-06-28", top_n=80, horizons=(5,))
    ret = geometry.build_returns(p, spells, panel["stock_id"].unique())
    # rebuild daily in both runs: otherwise the young stocks' arrival shifts the weekly rebuild schedule
    with_young = geometry.build_geometry(panel, ret, windows=(63, 750), every=1, verbose=False)
    without = geometry.build_geometry(panel[~panel["stock_id"].isin(young)], ret, windows=(63, 750), every=1, verbose=False)
    a = with_young[~with_young["stock_id"].isin(young)].set_index(["date", "stock_id"])["migration"]
    b = without.set_index(["date", "stock_id"])["migration"]
    young_in_63 = with_young.loc[with_young["stock_id"].isin(young), "peer_63"].notna().any()
    assert young_in_63                                                   # the young stocks do enter the 3-month graph
    assert a.notna().sum() > 100
    pd.testing.assert_series_equal(a.reindex(b.index), b, check_names=False)


def test_z5_scales_by_the_days_actually_summed():
    prices, spells, _ = universe.make_synthetic_sectors(n_stocks=5, n_sectors=2, end="2011-12-31", seed=2)
    day = pd.Timestamp("2011-06-15")
    p = prices[~((prices["stock_id"] == "S000") & (prices["date"] == day))]
    ret = geometry.build_returns(p, spells, ["S000"])
    t = ret.sessions.get_loc(day) + 2                                    # window has 3 valid days + the gap pair
    days = np.isfinite(ret.R[t - 4:t + 1, 0])
    expected = (np.nansum(ret.R[t - 4:t + 1, 0]) - ret.beta[t, 0] * ret.m[t - 4:t + 1][days].sum()) / (ret.sigma[t, 0] * np.sqrt(days.sum()))
    if days.sum() >= 4:
        assert ret.z5[t, 0] == pytest.approx(expected, rel=1e-9)
    else:
        assert np.isnan(ret.z5[t, 0])


def test_rank_offset_universe_is_the_next_hundred():
    prices, spells, _ = universe.make_synthetic_sectors(n_stocks=120, n_sectors=4, start="2010-01-01", end="2012-12-31", seed=4)
    top = universe.build_top_n_panel(prices, spells, "2011-01-01", "2012-06-29", top_n=30, horizons=(5,))
    nxt = universe.build_top_n_panel(prices, spells, "2011-01-01", "2012-06-29", top_n=30, horizons=(5,), skip=30)
    both = universe.build_top_n_panel(prices, spells, "2011-01-01", "2012-06-29", top_n=60, horizons=(5,))
    assert top.merge(nxt, on=["date", "stock_id"]).empty                       # disjoint on every day
    union = pd.concat([top, nxt])[["date", "stock_id"]].sort_values(["date", "stock_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(union, both[["date", "stock_id"]].sort_values(["date", "stock_id"]).reset_index(drop=True))


def test_compression_series_matches_the_geometry_measure(market):
    from nmg import regimes
    _, _, _, panel, ret = market
    g = geometry.build_geometry(panel, ret, windows=(63, 250), verbose=False)
    c = regimes.compression_series(panel, ret)
    raw = g.groupby("date")["compression"].first()
    assert np.allclose(raw.loc[c.index].to_numpy(), c["compression"].to_numpy(), equal_nan=True)


def test_group_difference_bootstrap():
    from nmg import evaluate
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2016-01-01", periods=2000)
    g = pd.Series(np.repeat(rng.random(40) > 0.5, 50), index=idx)            # groups come in 50-day spells
    v = pd.Series(rng.normal(0, 0.1, 2000) + 0.03 * g, index=idx)
    d, lo, hi = evaluate.block_bootstrap_group_diff(v, g)
    assert d == pytest.approx(v[g].mean() - v[~g].mean()) and lo < 0.03 < hi and lo > 0
    d0, lo0, hi0 = evaluate.block_bootstrap_group_diff(pd.Series(rng.normal(0, 0.1, 2000), index=idx), g)
    assert lo0 < 0 < hi0
