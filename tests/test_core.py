"""Checks on the pieces every lesson relies on: the loss, the yardstick, the universe and the folds."""
import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import pearsonr, spearmanr

from nmg import metrics, tensors, train, universe


def test_ic_loss_is_minus_pearson():
    rng = np.random.default_rng(0)
    s, t = rng.normal(size=(3, 40)), rng.normal(size=(3, 40))
    m = np.ones((3, 40), bool)
    m[1, 30:] = False                                   # padded slots are ignored
    loss = metrics.ic_loss(torch.tensor(s), torch.tensor(t), torch.tensor(m))
    expected = -np.mean([pearsonr(s[d, m[d]], t[d, m[d]])[0] for d in range(3)])
    assert float(loss) == pytest.approx(expected, abs=1e-6)


def test_ic_loss_has_gradients():
    s = torch.randn(2, 30, requires_grad=True)
    metrics.ic_loss(s, torch.randn(2, 30), torch.ones(2, 30, dtype=torch.bool)).backward()
    assert torch.isfinite(s.grad).all() and s.grad.abs().sum() > 0


def test_daily_ic_is_spearman():
    rng = np.random.default_rng(1)
    s, t = rng.normal(size=(2, 80)), rng.normal(size=(2, 80))
    m = np.ones((2, 80), bool)
    ic = metrics.daily_ic(s, t, m, pd.DatetimeIndex(["2020-01-01", "2020-01-02"]), min_names=10)
    assert ic.iloc[0] == pytest.approx(spearmanr(s[0], t[0])[0])


def test_gaussian_rank_is_standard_normal_scores_per_day():
    v = pd.Series([3.0, 1.0, 2.0, np.nan, 10.0, 20.0])
    d = pd.Series(["a", "a", "a", "a", "b", "b"])
    g = tensors.gaussian_rank(v, d)
    assert g.iloc[1] < g.iloc[2] < g.iloc[0] and np.isnan(g.iloc[3])
    assert g.iloc[2] == pytest.approx(0.0) and g.iloc[4] == pytest.approx(-g.iloc[5])


@pytest.fixture(scope="module")
def small_market():
    return universe.make_synthetic(n_stocks=60, start="2010-01-01", end="2014-06-30", seed=3)


def test_universe_size_and_no_lookahead(small_market):
    prices, spells = small_market
    panel = universe.build_top_n_panel(prices, spells, "2011-01-01", "2013-12-31", top_n=20)
    assert panel.groupby("date").size().max() <= 20
    assert panel["date"].max() <= pd.Timestamp("2013-12-31")
    # Changing trading after a date must not change any selection made before it.
    cut = pd.Timestamp("2012-07-02")
    shocked = prices.copy()
    later = shocked["date"] >= cut
    shocked.loc[later, "turnover_inr"] = shocked.loc[later, "turnover_inr"].to_numpy()[::-1]
    panel2 = universe.build_top_n_panel(shocked, spells, "2011-01-01", "2013-12-31", top_n=20)
    before = lambda p: p.loc[p["date"] < cut, ["date", "stock_id"]].reset_index(drop=True)
    pd.testing.assert_frame_equal(before(panel), before(panel2))


def test_labels_stop_at_the_end_of_the_period(small_market):
    prices, spells = small_market
    panel = universe.build_top_n_panel(prices, spells, "2011-01-01", "2013-12-31", top_n=20, horizons=(5,))
    last = panel["date"].max()
    assert panel.loc[panel["date"] == last, "fwd_5"].isna().all()


def test_folds_are_purged_and_start_where_asked(small_market):
    prices, spells = small_market
    panel = universe.build_top_n_panel(prices, spells, "2011-01-01", "2013-12-31", top_n=20, horizons=(5,))
    x_cols = tensors.add_inputs_and_target(panel, "fwd_5")
    dd = tensors.pack_panel(panel, x_cols)
    tr, va, te = train.fold_days(dd, 2013, 5, "2011-06-01")
    assert dd.sessions[tr[0]] >= pd.Timestamp("2011-06-01")
    assert tr.max() + 1 + 5 < va.min()                  # training labels exit before validation starts
    assert va.max() + 1 + 5 < te.min()                  # validation labels exit before the test year
    assert (dd.sessions[te].year == 2013).all()


def test_ale_recovers_a_known_interaction_and_ignores_impossible_cells():
    from nmg import probe
    rng = np.random.default_rng(0)
    X = rng.uniform(-0.5, 0.5, (20000, 3)).astype("float32")
    f = lambda x: 2 * x[..., 0] + x[..., 1] ** 2 + 3 * x[..., 0] * x[..., 2]
    e, a = probe.ale_1d(f, X, 0)
    assert np.polyfit(e, a, 1)[0] == pytest.approx(2.0, abs=0.05)
    m, _ = probe.ale_2d(f, X, 0, 2)
    assert m[0, 0] > 0.4 and m[-1, -1] > 0.4 and m[0, -1] < -0.4      # 3 * x0 * x2 at the corners
    assert np.nanmax(np.abs(probe.ale_2d(f, X, 0, 1)[0])) < 1e-6        # x0 and x1 do not interact
    z = rng.uniform(-0.5, 0.5, 20000)
    Xc = np.c_[z, -z + rng.normal(0, 0.05, 20000), z].astype("float32")
    mc, n = probe.ale_2d(f, Xc, 0, 1)
    assert np.isnan(mc[0, 0]) and n[0, 0] == 0                           # no stock is low on both


def test_epoch_choice_uses_only_blocks_before_the_test_year(small_market):
    from nmg import models
    prices, spells = small_market
    panel = universe.build_top_n_panel(prices, spells, "2011-01-01", "2013-12-31", top_n=60, horizons=(5,))
    dd = tensors.pack_panel(panel, tensors.add_inputs_and_target(panel, "fwd_5"))   # >= 50 names a day for the IC
    hp = train.HP_LESSON1 | dict(batch_days=8)
    e, curves, _ = train.choose_epochs(lambda: models.MLP(dd.F, 8, 0.0), dd, 2013, 5, "2011-01-01", [0], hp, "cpu",
                                       max_epochs=2, n_blocks=2)
    assert set(curves["block"]) == {2013, 2012} and 1 <= e <= 2
    for blk in (2013, 2012):                              # every inner block ends before its own year starts
        _, va, _ = train.fold_days(dd, blk, 5, "2011-01-01")
        assert dd.sessions[va].max() < pd.Timestamp(f"{blk}-01-01")


def test_ale_2d_does_not_depend_on_feature_order_when_features_are_correlated():
    from scipy.stats import rankdata
    from nmg import probe
    rng = np.random.default_rng(0)
    n = 20000
    z = rng.normal(size=n)
    a, b = z, 0.8 * z + 0.6 * rng.normal(size=n)                    # correlation about 0.8
    X = np.c_[rankdata(a) / n - 0.5, rankdata(b) / n - 0.5].astype("float32")
    for f in (lambda x: 3 * x[..., 0] * x[..., 1], lambda x: np.maximum(x[..., 0] + x[..., 1], 0)):
        m_ab, _ = probe.ale_2d(f, X, 0, 1)
        m_ba, _ = probe.ale_2d(f, X, 1, 0)
        assert np.nanmax(np.abs(m_ab - m_ba.T)) < 1e-6             # symmetric function, symmetric map
    additive = lambda x: 2 * x[..., 0] + x[..., 1] ** 2
    assert np.nanmax(np.abs(probe.ale_2d(additive, X, 0, 1)[0])) < 1e-6


def test_checkpoints_resume_without_retraining(small_market, tmp_path):
    from nmg import models
    prices, spells = small_market
    panel = universe.build_top_n_panel(prices, spells, "2011-01-01", "2013-12-31", top_n=60, horizons=(5,))
    dd = tensors.pack_panel(panel, tensors.add_inputs_and_target(panel, "fwd_5"))
    hp = train.HP_LESSON1 | dict(batch_days=8)
    make = lambda: models.MLP(dd.F, 8, 0.0)
    kw = dict(test_years=(2013,), checkpoint=str(tmp_path))
    a = train.walk_forward_fixed(dd, 5, "2011-01-01", [0, 1], {2013: 2}, hp, "cpu", make_model=make, **kw)
    calls = []
    real_fit = train.fit
    train.fit = lambda *args, **kwargs: calls.append(1) or real_fit(*args, **kwargs)
    try:
        b = train.walk_forward_fixed(dd, 5, "2011-01-01", [0, 1], {2013: 2}, hp, "cpu", make_model=make, **kw)
    finally:
        train.fit = real_fit
    assert calls == []                                             # nothing retrained
    assert np.array_equal(np.nan_to_num(a.scores["mlp"]), np.nan_to_num(b.scores["mlp"]))
