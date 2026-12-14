"""Lesson 4b: the reload fingerprint matches lesson 4's notebook, and the trading rules do what they claim."""
import hashlib, inspect, json, re
import numpy as np
import pandas as pd
import pytest

from nmg import library, models, pipeline4, portfolio, sequences, tensors, trading, train, universe


@pytest.mark.parametrize("dry", [True, False])
def test_fingerprint_matches_lesson4_notebook(dry):
    """Recompute the fingerprint with the notebook's own line of code."""
    src = open("notebooks/src/lesson4_information.py").read()
    line = re.search(r"FINGERPRINT = (hashlib.sha1\(.*?\.hexdigest\(\)\[:8\])", src, re.S).group(1)
    s = pipeline4.settings(dry)
    env = dict(hashlib=hashlib, json=json, inspect=inspect, train=train, library=library, sequences=sequences,
               models=models, universe=universe, H=5, TRAIN_START="2011-01-01", TOP_N=200, HP=train.HP_LESSON1,
               MAX_EPOCHS=s["max_epochs"], SEEDS_CHOOSE=s["seeds_choose"])
    assert eval(line, env) == pipeline4.fingerprint(dry)


@pytest.fixture(scope="module")
def mkt():
    prices, spells, _ = universe.make_synthetic_ohlc(n_stocks=120, start="2010-01-01", end="2013-12-31")
    panel = universe.build_top_n_panel(prices[universe.PRICE_COLS], spells, "2011-01-01", "2013-06-28", top_n=60, horizons=(5,))
    dd = tensors.attach_ids(tensors.pack_panel(panel, tensors.add_inputs_and_target(panel, "fwd_5")), panel)
    fwd = dd.pack(panel["fwd_5"].to_numpy())
    cost = portfolio.liquidity_cost(dd, dd.pack(panel["tv126"].to_numpy()))
    return panel, dd, fwd, cost


def test_no_buffer_equals_lesson4_deciles(mkt):
    _, dd, fwd, cost = mkt
    rng = np.random.default_rng(0)
    score = np.where(dd.exists, rng.standard_normal(dd.exists.shape), np.nan)
    days = np.arange(20, dd.D - 10)
    a = portfolio.decile_portfolios(dd, score, fwd, cost, days)
    b = trading.buffered_portfolios(dd, score, fwd, cost, days, buffer=False)
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-6)


def test_buffer_cuts_turnover_and_keeps_rules(mkt):
    _, dd, fwd, cost = mkt
    rng = np.random.default_rng(1)
    score = np.where(dd.exists, rng.standard_normal(dd.exists.shape), np.nan)
    days = np.arange(20, dd.D - 10)
    raw = trading.buffered_portfolios(dd, score, fwd, cost, days, buffer=False)
    buf = trading.buffered_portfolios(dd, score, fwd, cost, days, buffer=True)
    assert buf["turnover"].mean() < raw["turnover"].mean()
    # held names that fall out of the top 30% must go; names kept were all in the top 30%
    order = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
    assert trading._pick(order, {"C", "J"}, k=2, keep_n=3) == {"C", "A"}


def test_smooth_is_a_trailing_mean_per_stock(mkt):
    panel, dd, _, _ = mkt
    rng = np.random.default_rng(2)
    score = np.where(dd.exists, rng.standard_normal(dd.exists.shape), np.nan)
    sm = trading.smooth(dd, score)
    z = trading.zscore_days(score, dd.exists)
    r = 500
    d, s, sid = dd.day[r], dd.slot[r], panel["stock_id"].iloc[r]
    rows = panel.index[(panel["stock_id"] == sid) & (panel["date"] <= panel["date"].iloc[r])][-5:]
    want = np.mean([z[dd.day[i], dd.slot[i]] for i in rows])
    assert abs(sm[d, s] - want) < 1e-5


def test_combine_of_identical_scores_is_their_zscore(mkt):
    _, dd, _, _ = mkt
    score = np.where(dd.exists, np.random.default_rng(3).standard_normal(dd.exists.shape), np.nan)
    np.testing.assert_allclose(trading.combine(dd, score, score), trading.zscore_days(score, dd.exists), equal_nan=True)


@pytest.mark.parametrize("dry", [True, False])
def test_hybrid_fingerprint_matches_lesson4c_notebook(dry):
    from nmg import hybrid
    src = open("notebooks/src/lesson4c_hybrid.py").read()
    line = re.search(r"FP = (hashlib.sha1\(.*?\.hexdigest\(\)\[:8\])", src, re.S).group(1)
    env = dict(hashlib=hashlib, json=json, inspect=inspect, train=train, hybrid=hybrid, H=5, TRAIN_START="2011-01-01",
               S=pipeline4.settings(dry))
    assert eval(line, env) == pipeline4.hybrid_fingerprint(dry)


@pytest.mark.parametrize("dry", [True, False])
def test_lesson5_fingerprint_matches_notebook(dry):
    from nmg import attention
    src = open("notebooks/src/lesson5_relations.py").read()
    line = re.search(r"FP = (hashlib.sha1\(.*?\.hexdigest\(\)\[:8\])", src, re.S).group(1)
    code = np.arange(12).reshape(3, 4)
    s = pipeline4.settings(dry)
    env = dict(hashlib=hashlib, json=json, inspect=inspect, train=train, attention=attention, H=5, TRAIN_START="2011-01-01",
               S=s, ckpt_h="folder", industry_code=code)
    assert eval(line, env) == pipeline4.lesson5_fingerprint(dry, "folder", code)


@pytest.mark.parametrize("dry", [True, False])
def test_lesson5b_fingerprint_matches_notebook(dry):
    import nmg, nmg.metrics
    from nmg import attention, attention2, globalpeers
    src = open("notebooks/src/lesson5b_smarter_relations.py").read()
    line = re.search(r"FP = (hashlib.sha1\(.*?\.hexdigest\(\)\[:8\])", src, re.S).group(1)
    a, g, gr, cm = np.arange(6).reshape(2, 3), np.ones((2, 3), int), np.zeros((2, 3, 4), "float32"), np.zeros((2, 3, 3), "float16")
    raw = pd.DataFrame({"x": [1.0, 2.0]})
    env = dict(hashlib=hashlib, json=json, inspect=inspect, train=train, attention=attention, attention2=attention2, globalpeers=globalpeers,
               nmg=nmg, pd=pd, H=5, TRAIN_START="2011-01-01", S=pipeline4.settings(dry), ckpt_h="folder", industry_code=a, group_code=g,
               inputs=dict(gresp=gr, comove=cm), raw=raw)
    assert eval(line, env) == pipeline4.lesson5b_fingerprint(dry, "folder", a, g, gr, cm, raw)
