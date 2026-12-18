"""The freeze and holdout helpers: stack, frozen rule, robustness and power statistics."""
import numpy as np
import pandas as pd
import pytest

from nmg import final, trading9 as t9


def test_stack_is_standardised_and_missing_where_any_model_is():
    rng = np.random.default_rng(0)
    a, b, c = (rng.normal(size=(4, 30)) for _ in range(3))
    ex = np.ones((4, 30), bool)
    b[1, 3] = np.nan
    s = final.stack([a, b, c], ex)
    assert np.isnan(s[1, 3]) and np.isfinite(s[0]).all()
    assert abs(np.nanmean(s[2])) < 1e-6 and abs(np.nanstd(s[2]) - 1) < 0.05
    same = final.stack([a, a, a], ex)
    assert np.allclose(np.corrcoef(same[0], a[0])[0, 1], 1)


def test_frozen_rule_takes_the_best_mean_net_excess():
    idx = pd.bdate_range("2016-01-01", periods=50)
    runs = [pd.DataFrame({"top": np.full(50, 0.001 * (i % 7)), "universe": 0.0, "cost_top": 0.0}, index=idx) for i in range(72)]
    i, rule = final.frozen_rule(runs)
    assert i == 6 and rule == t9.GRID[6]


def test_drawdown_and_beta():
    idx = pd.bdate_range("2017-01-02", periods=500)
    top = np.r_[np.full(250, 0.01), np.full(250, -0.005)]
    p = pd.DataFrame({"top": top, "universe": 0.0, "cost_top": 0.0}, index=idx)
    d = final.drawdown_stats(p)
    assert d["max_drawdown"] == pytest.approx(-250 * 0.001, rel=1e-6)
    m = np.random.default_rng(1).normal(0, 0.02, 500)
    q = pd.DataFrame({"top": 1.2 * m, "universe": m, "cost_top": 0.0}, index=idx)
    assert final.book_beta(q) == pytest.approx(1.2, rel=1e-6)


def test_capacity_formula():
    tv = np.full((5, 10), 1e8)
    assert final.capacity(tv, np.ones((5, 10), bool), np.arange(5), names=10, participation=0.05) == pytest.approx(0.05 * 10 * 5 * 1e8)


def test_power_behaves():
    rng = np.random.default_rng(2)
    strong = pd.Series(rng.normal(0.05, 0.2, 2000))
    weak = pd.Series(rng.normal(0.005, 0.2, 2000))
    ps, pw_ = final.power(strong, 700, 0.05 / 3), final.power(weak, 700, 0.05 / 3)
    assert ps["power_if_dev_effect_holds"] > 0.95 and pw_["power_if_dev_effect_holds"] < 0.3
    assert 0.5 < ps["se_holdout"] / (0.2 / np.sqrt(700)) < 1.5        # about the iid value (block bootstrap with ~33 blocks is noisy)


def test_deflated_sharpe_falls_with_more_trials():
    vals = [final.deflated_sharpe(0.15, 400, n, 0.05) for n in (10, 100, 1000)]
    assert vals[0] > vals[1] > vals[2] and 0 <= vals[2] <= 1


@pytest.mark.parametrize("top_n,skip", [(40, 0), (40, 40), (500, 0)])
def test_memory_light_panel_equals_the_original(top_n, skip):
    from nmg import universe
    prices, spells, _ = universe.make_synthetic_ohlc(n_stocks=120, start="2010-01-01", end="2013-12-31")
    p = prices[universe.PRICE_COLS]
    a = universe.build_top_n_panel(p, spells, "2011-01-01", "2013-06-28", top_n=top_n, horizons=(5,), skip=skip)
    b = final.build_panel(p, spells, "2011-01-01", "2013-06-28", top_n=top_n, horizons=(5,), skip=skip)
    pd.testing.assert_frame_equal(a, b[a.columns])
