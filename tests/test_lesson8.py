"""Lesson 8: the signature satisfies its defining identities; the features are aligned with the right stock-days."""
import itertools

import numpy as np
import pytest

from nmg import signature as sg


def _parts(S, d):
    return S[:, :d], S[:, d:d + d * d].reshape(-1, d, d), S[:, d + d * d:].reshape(-1, d, d, d)


def _tensor_product(A, B, d):
    """Truncated product of two signatures in the tensor algebra (Chen's identity)."""
    a1, a2, a3 = _parts(A, d)
    b1, b2, b3 = _parts(B, d)
    c1 = a1 + b1
    c2 = a2 + b2 + a1[:, :, None] * b1[:, None, :]
    c3 = (a3 + b3 + a2[:, :, :, None] * b1[:, None, None, :] + a1[:, :, None, None] * b2[:, None, :, :])
    return np.concatenate([c1, c2.reshape(len(A), -1), c3.reshape(len(A), -1)], 1)


@pytest.fixture
def paths():
    return np.random.default_rng(0).normal(size=(50, 30, 4)).cumsum(1)


def test_straight_line_is_the_tensor_exponential():
    D = np.random.default_rng(1).normal(size=(7, 4))
    S1, S2, S3 = _parts(sg.signature(np.stack([np.zeros_like(D), D], 1)), 4)
    np.testing.assert_allclose(S1, D)
    np.testing.assert_allclose(S2, D[:, :, None] * D[:, None, :] / 2)
    np.testing.assert_allclose(S3, D[:, :, None, None] * D[:, None, :, None] * D[:, None, None, :] / 6)


def test_chen_identity(paths):
    whole = sg.signature(paths)
    left, right = sg.signature(paths[:, :13]), sg.signature(paths[:, 12:])
    np.testing.assert_allclose(whole, _tensor_product(left, right, 4), atol=1e-9)


def test_shuffle_identities(paths):
    S1, S2, S3 = _parts(sg.signature(paths), 4)
    for i, j, k in itertools.product(range(4), repeat=3):
        np.testing.assert_allclose(S1[:, i] * S1[:, j], S2[:, i, j] + S2[:, j, i], atol=1e-9)
        np.testing.assert_allclose(S1[:, i] * S2[:, j, k], S3[:, i, j, k] + S3[:, j, i, k] + S3[:, j, k, i], atol=1e-9)


def test_level_two_is_the_iterated_integral(paths):
    """S(i, j) = integral of (x_i - x_i(0)) dx_j, exact for piecewise-linear paths with the midpoint rule."""
    S2 = _parts(sg.signature(paths), 4)[1]
    x = paths - paths[:, :1]
    mid, dx = (x[:, 1:] + x[:, :-1]) / 2, np.diff(paths, axis=1)
    np.testing.assert_allclose(S2, np.einsum("nki,nkj->nij", mid, dx), atol=1e-9)


def test_names_constants_and_reparametrisation_invariance(paths):
    names = sg.term_names()
    assert len(names) == 84 and names[0] == "t" and names[4] == "t,t" and names[-1] == "r,r,r"
    assert sg.constant_terms(names).sum() == 3
    fine = np.repeat(paths, 2, axis=1)                    # the same path with every point doubled
    np.testing.assert_allclose(sg.signature(fine), sg.signature(paths), atol=1e-9)


def test_paths_from_bars_reads_the_right_bars():
    L = 60
    bars = np.zeros((200, 6), "float32")
    bars[:, 0] = np.arange(200) * 0.01                     # log close rises 1% a bar
    bars[:, 2], bars[:, 3] = 0.05, 0.0                     # range log(h/l) = 0.05
    bars[:, 5] = np.log1p(np.arange(200))
    idx = np.arange(100, 160)[None, :]
    P = sg.paths_from_bars(bars, idx)
    assert P.shape == (1, L + 1, 4)
    np.testing.assert_allclose(P[0, 0], 0)                  # base point
    np.testing.assert_allclose(P[0, -1, :3], [1.0, 0.59, np.log1p(159) - np.log1p(100)], rtol=1e-5)
    np.testing.assert_allclose(P[0, 1:, 3], 0.05)
    S = sg.signature(P)
    names = sg.term_names()
    assert S[0, names.index("p")] == pytest.approx(0.59, rel=1e-5)
    assert S[0, names.index("r")] == pytest.approx(0.05, rel=1e-5)


def test_rank_days_matches_the_lessons_ranks():
    rng = np.random.default_rng(2)
    v = rng.normal(size=(3, 6, 2)).astype("float32")
    ex = np.ones((3, 6), bool)
    ex[0, 5] = False
    v[1, 2, 0] = np.nan
    R = sg.rank_days(v, ex)
    assert R[0, 5].tolist() == [0, 0] and R[1, 2].tolist() == [0, 0]
    ok = ex[0]
    expect = (np.argsort(np.argsort(v[0, ok, 0])) + 1) / ok.sum() - 0.5
    np.testing.assert_allclose(R[0, ok, 0], expect)
    assert np.isclose(R[2, :, 1].max(), 0.5)


def test_describe_reads_every_term():
    for n in sg.term_names():
        assert sg.describe(n)
    assert "late" in sg.describe("t,p") and "average level" in sg.describe("p,t")


def test_identical_rankings_are_grouped():
    rng = np.random.default_rng(3)
    P = rng.normal(size=(400, 61, 4)).astype("float32").cumsum(1)
    P[:, :, 0] = np.linspace(0, 1, 61)
    P[:, 0] = 0
    raw = sg.signature(P)[:, ~sg.constant_terms(sg.term_names())]
    names = [n for n, k in zip(sg.term_names(), ~sg.constant_terms(sg.term_names())) if k]
    X = sg.rank_days(raw.reshape(4, 100, -1), np.ones((4, 100), bool))
    groups = [[names[i] for i in g] for g in sg.identical_groups(X, names, np.arange(4))]
    assert ["p", "p,p,p"] in groups and ["v", "v,v,v"] in groups
    assert sum(len(g) for g in groups) == len(names)
