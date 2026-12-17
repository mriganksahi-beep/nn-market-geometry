"""Lesson 10: point-in-time exposures, neutralisation removes them, the Sharpe test and the re-aimed layer behave."""
import numpy as np
import pandas as pd
import pytest
import torch

from nmg import lesson10 as l10
from nmg.tensors import DayData


class _DD:
    """Minimal stand-in for DayData: sessions, ids, exists."""
    def __init__(self, sessions, ids):
        self.sessions = sessions
        self.ids = ids
        self.exists = np.array([[s is not None for s in row] for row in ids])


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(0)
    sess = pd.bdate_range("2015-01-01", periods=700)
    n = 60
    ind = np.repeat(np.arange(3), n // 3)                      # three planted industries
    mkt = rng.normal(0, 0.01, len(sess))
    fac = rng.normal(0, 0.01, (len(sess), 3))
    beta = rng.uniform(0.5, 1.5, n)
    r = mkt[:, None] * beta + fac[:, ind] + rng.normal(0, 0.01, (len(sess), n))
    stocks = [f"s{i}" for i in range(n)]
    rets = pd.DataFrame(r, index=sess, columns=stocks)
    days = sess[300:]
    ids = np.array([stocks] * len(days), dtype=object)
    dd = _DD(days, ids)
    size = np.exp(rng.normal(20, 1, ids.shape))
    return dd, rets, size, beta, ind


def test_exposures_find_beta_and_planted_industries(market):
    dd, rets, size, beta, ind = market
    E = l10.risk_exposures(dd, rets, size, dict(l10.RISK, n_pcs=3))
    d = 100
    assert np.corrcoef(E[d, :, 0], beta)[0, 1] > 0.8
    # stocks of the same planted industry have similar loadings: industry explains most of the loading variance
    load = E[d, :, 2:4]                                        # three industries span two directions after the market
    within = sum(((load[ind == g] - load[ind == g].mean(0)) ** 2).sum() for g in range(3))
    total = ((load - load.mean(0)) ** 2).sum()
    assert within / total < 0.3


def test_exposures_use_only_the_past(market):
    dd, rets, size, beta, ind = market
    E = l10.risk_exposures(dd, rets, size)
    future = rets.copy()
    cut = dd.sessions[150]
    future.loc[future.index > cut] = np.random.default_rng(9).normal(0, 0.05, future.loc[future.index > cut].shape)
    E2 = l10.risk_exposures(dd, future, size)
    np.testing.assert_array_equal(E[:151], E2[:151])


def test_neutralised_score_carries_no_exposure(market):
    dd, rets, size, beta, ind = market
    E = l10.risk_exposures(dd, rets, size)
    rng = np.random.default_rng(1)
    score = (E[..., 0] * 2 + E[..., 2] + rng.normal(size=E.shape[:2])).astype("float32")
    out = l10.neutralise(score, E, dd.exists)
    d = 200
    for k in range(E.shape[-1]):
        assert abs(np.corrcoef(out[d], E[d, :, k])[0, 1]) < 1e-6
    assert abs(np.nanmean(out[d])) < 1e-6 and abs(np.nanstd(out[d]) - 1) < 0.05


def test_stocks_without_exposures_keep_their_score(market):
    dd, rets, size, beta, ind = market
    E = l10.risk_exposures(dd, rets, size)
    E[:, 0, 0] = np.nan                                         # stock 0 lacks a beta
    score = np.random.default_rng(2).normal(size=E.shape[:2]).astype("float32")
    out = l10.neutralise(score, E, dd.exists)
    assert np.isfinite(out[:, 0]).all()


def test_sharpe_diff_is_zero_for_identical_books_and_sees_a_better_one():
    idx = pd.bdate_range("2017-01-01", periods=1000)
    rng = np.random.default_rng(3)
    a = pd.DataFrame({"top": rng.normal(0.001, 0.02, len(idx)), "universe": 0.0, "cost_top": 0.0}, index=idx)
    r = l10.sharpe_diff(a, a)
    assert r["diff"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0
    b = a.assign(top=a["top"] * 0.5 + 0.0005)                    # same noise halved, plus return: higher Sharpe
    r = l10.sharpe_diff(b, a)
    assert r["diff"] > 0 and r["ci_low"] > 0


def test_horizon_head_keeps_layer_when_frozen_and_never_mutates_it():
    rng = np.random.default_rng(4)
    D, N, F = 400, 80, 6
    prof = rng.normal(size=(D, N, F)).astype("float32")
    Y = (prof[..., 0] + rng.normal(size=(D, N))).astype("float32")
    M = np.ones((D, N), bool)
    head0 = torch.nn.Linear(F, 1)
    before = {k: v.clone() for k, v in head0.state_dict().items()}
    head, step, hist = l10.fit_horizon_head(head0, prof, Y, M, np.arange(300), np.arange(320, 400), 0,
                                            dict(l10.HP_T1, lr=0.0, max_steps=30))
    assert step == 0
    head, step, hist = l10.fit_horizon_head(head0, prof, Y, M, np.arange(300), np.arange(320, 400), 0)
    assert dict(hist)[step] == max(v for _, v in hist) and dict(hist)[step] > hist[0][1]
    assert all(torch.equal(before[k], v) for k, v in head0.state_dict().items())


def test_blend_is_standardised_and_weighted():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(5, 50)), rng.normal(size=(5, 50))
    ex = np.ones((5, 50), bool)
    z = l10.blend(a, b, ex, 0.0)
    assert np.allclose(np.corrcoef(z[0], a[0])[0, 1], 1)
    z = l10.blend(a, b, ex)
    assert abs(z[1].mean()) < 1e-6 and abs(z[1].std() - 1) < 0.05


def test_uncovered_stocks_keep_the_same_spread(market):
    dd, rets, size, beta, ind = market
    E = l10.risk_exposures(dd, rets, size)
    E[:, :10, 0] = np.nan                                       # ten stocks lack exposures
    rng = np.random.default_rng(7)
    score = (E[..., 2] * 3 + rng.normal(size=E.shape[:2])).astype("float32")
    score[:, :10] = rng.normal(size=(score.shape[0], 10)) * 3   # uncovered stocks' raw scores
    out = l10.neutralise(score, E, dd.exists)
    z = (score - score.mean(1, keepdims=True)) / score.std(1, keepdims=True)
    for d in (50, 200):
        cov = out[d, 10:]
        assert abs(cov.std() - z[d, 10:].std()) / z[d, 10:].std() < 0.05 * 3


def test_new_entrants_get_exposures_at_once(market):
    dd, rets, size, beta, ind = market
    ids = dd.ids.copy()
    ids[:30, 5] = None                                           # stock 5 joins on day 30, mid-block
    dd2 = type(dd)(dd.sessions, ids)
    E = l10.risk_exposures(dd2, rets, size)
    assert np.isfinite(E[30, 5]).all()
