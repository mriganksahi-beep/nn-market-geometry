"""Checks on lesson 4's pieces: the Alpha158 library, the sequence index, the selection rank and the portfolios."""
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import percentileofscore

from nmg import library, portfolio, sequences, tensors, train, universe


def _bars(n=150, seed=1, sid="A", factor=1.0):
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.02, n))
    o = c * np.exp(rng.normal(0, 0.005, n))
    h, l = np.maximum(o, c) * 1.01, np.minimum(o, c) * 0.99
    v = rng.integers(1000, 5000, n).astype(float)
    return pd.DataFrame(dict(stock_id=sid, date=pd.bdate_range("2020-01-01", periods=n), open=o, high=h, low=l,
                             close=c, adj_close=c * factor, volume=v, turnover_inr=v * (h + l + c) / 3))


def test_library_matches_pandas_definitions():
    pr = _bars()
    f = library.alpha158(pr).set_index("date")
    C, H, V = (pd.Series(pr[k].to_numpy(), index=f.index) for k in ("close", "high", "volume"))
    d = 20
    ref = {"MA20": C.rolling(d).mean() / C, "STD20": C.rolling(d).std() / C, "ROC20": C.shift(d) / C,
           "QTLD20": C.rolling(d).quantile(0.2) / C, "CORR20": C.rolling(d).corr(np.log(V + 1)),
           "RANK20": C.rolling(d).apply(lambda x: percentileofscore(x, x[-1]) / 100, raw=True),
           "IMAX20": H.rolling(d).apply(lambda x: x.argmax() + 1, raw=True) / d,
           "BETA20": C.rolling(d).apply(lambda y: np.polyfit(np.arange(d), y, 1)[0], raw=True) / C,
           "VMA20": V.rolling(d).mean() / V}
    for k, r in ref.items():
        a = f[k].astype(float)
        m = a.notna() & r.notna()
        assert m.sum() > 100 and np.abs(a[m] - r[m]).max() < 1e-5, k
    assert len(library.NAMES) == 158 and f[library.NAMES].iloc[61:].notna().all().all()


def test_library_unchanged_by_a_split():
    """A 2-for-1 split mid-sample (raw prices halve, volume doubles, adj_close continuous) must change no feature."""
    pr = _bars()
    split = pr.copy()
    later = split.index >= 100
    for k in ("open", "high", "low", "close"):
        split.loc[later, k] = split.loc[later, k] / 2
    split.loc[later, "volume"] = split.loc[later, "volume"] * 2
    a = library.alpha158(pr)[library.NAMES].to_numpy()
    b = library.alpha158(split)[library.NAMES].to_numpy()
    np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True)


def test_library_handles_short_histories():
    f = library.alpha158(_bars(30))
    assert len(f) == 30 and f["MA60"].isna().all() and f["KMID"].notna().all()


def test_library_uses_no_future_bars():
    pr = _bars(120)
    full = library.alpha158(pr)
    cut = library.alpha158(pr.iloc[:100])
    np.testing.assert_allclose(full[library.NAMES].iloc[:100].to_numpy(), cut[library.NAMES].to_numpy(), equal_nan=True)


@pytest.fixture(scope="module")
def small_market():
    prices, spells, _ = universe.make_synthetic_ohlc(n_stocks=120, start="2010-01-01", end="2013-12-31")
    panel = universe.build_top_n_panel(prices[universe.PRICE_COLS], spells, "2011-01-01", "2013-06-28", top_n=60, horizons=(5,))
    x = tensors.add_inputs_and_target(panel, "fwd_5")
    dd = tensors.attach_ids(tensors.pack_panel(panel, x), panel)
    return prices, panel, dd


def test_selection_rank_is_recorded(small_market):
    _, panel, _ = small_market
    assert panel["sel_rank"].between(1, 60).all()
    assert panel.groupby("date")["sel_rank"].apply(lambda r: r.is_unique).all()


def test_sequence_index_points_at_the_stocks_own_past_bars(small_market):
    prices, panel, dd = small_market
    sd = sequences.build_sequences(prices, dd, panel)
    rng = np.random.default_rng(0)
    for r in rng.choice(len(panel), 20, replace=False):
        d, s = dd.day[r], dd.slot[r]
        sid, date = panel["stock_id"].iloc[r], panel["date"].iloc[r]
        own = prices[(prices["stock_id"] == sid) & (prices["date"] <= date)].sort_values("date").tail(60)
        np.testing.assert_allclose(sd.bars[sd.index[d, s], 0], np.log(own["adj_close"].to_numpy()), rtol=1e-6)
        assert sd.valid[d, s]
    x = sd.torch("cpu")[0][torch.arange(5)]
    assert x.shape == (5, dd.nmax, 60, 6) and torch.isfinite(x).all() and x.abs().max() <= sequences.CLIP
    assert torch.allclose(x[:, :, -1, 0], torch.zeros(1))          # today's close relative to itself
    # rebuild day 3's input by hand: log(field / today's close) (volume: log1p ratio), z across valid stocks, clip
    d = 3
    g = sd.bars[sd.index[d]]                                       # (N, 60, 6)
    raw = g.copy()
    raw[..., :5] = g[..., :5] - g[:, -1:, 0:1]
    raw[..., 5] = g[..., 5] - g[:, -1:, 5]
    v = sd.valid[d]
    mu, sdv = raw[v].mean(0), raw[v].std(0)
    want = np.clip((raw - mu) / (sdv + 1e-8), -sequences.CLIP, sequences.CLIP) * v[:, None, None]
    np.testing.assert_allclose(x[d].numpy(), want, atol=2e-4)


def test_portfolio_perfect_foresight_and_static_turnover(small_market):
    _, panel, dd = small_market
    fwd = dd.pack(panel["fwd_5"].to_numpy())
    cost = portfolio.liquidity_cost(dd, dd.pack(panel["tv126"].to_numpy()))
    days = np.arange(20, dd.D - 10)
    p = portfolio.decile_portfolios(dd, fwd, fwd, cost, days)
    assert (p["top"] > p["bottom"]).all()
    static = dd.pack(pd.factorize(panel["stock_id"])[0].astype(float))     # same ranking of the same stocks every day
    q = portfolio.decile_portfolios(dd, static, fwd, cost, days)
    stable = dd.sessions[days][(dd.sessions[days].month.isin([2, 3, 4, 5, 8, 9, 10, 11]))]
    assert q.loc[q.index.isin(stable), "turnover"].dropna().eq(0).all()


def test_ridge_fit_unchanged_by_blockwise_accumulation(small_market):
    _, _, dd = small_market
    tr, va = np.arange(30, 400), np.arange(420, 500)
    beta, a = train.ridge_fit(dd, tr, va)
    m = dd.labelled[tr]
    X, y = dd.X[tr][m].astype(float), dd.Y[tr][m].astype(float)
    Xc, yc = X - X.mean(0), y - y.mean()
    np.testing.assert_allclose(beta, np.linalg.solve(Xc.T @ Xc + a * np.eye(dd.F), Xc.T @ yc), rtol=1e-6, atol=1e-9)


def test_rank_library_matches_pandas_ranks(small_market):
    prices, panel, _ = small_market
    lib = library.alpha158(prices, panel["stock_id"].unique(), keep=panel[["stock_id", "date"]])
    ranks, cols = library.rank_library(panel, lib)
    m = panel[["date", "stock_id"]].merge(lib, on=["stock_id", "date"], how="left")
    want = m.groupby("date")[library.NAMES].rank(pct=True).to_numpy("float32")
    np.testing.assert_allclose(ranks, want, equal_nan=True)
    assert len(lib) == len(panel)                      # only the panel's rows are kept


def test_two_stage_panel_equals_full_build():
    """Building the panel from only the stocks the rule ever picks gives exactly the full-market panel."""
    prices, spells, _ = universe.make_synthetic_ohlc(n_stocks=150, start="2010-01-01", end="2013-12-31")
    prices = prices[universe.PRICE_COLS]
    full = universe.build_top_n_panel(prices, spells, "2011-01-01", "2013-06-28", top_n=60, horizons=(5,))
    ids = universe.select_universe(prices[["date", "stock_id", "turnover_inr"]], spells, "2013-06-28", 60)[0]["stock_id"].unique()
    assert len(ids) < 150
    sub = universe.build_top_n_panel(prices[prices["stock_id"].isin(ids)], spells, "2011-01-01", "2013-06-28", top_n=60, horizons=(5,))
    pd.testing.assert_frame_equal(full, sub)
