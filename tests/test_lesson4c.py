"""Lesson 4c: the hybrid trains through the unchanged training loop, and its parts are wired as described."""
import numpy as np
import torch
import pytest

from nmg import hybrid, sequences, tensors, train, universe


@pytest.fixture(scope="module")
def data():
    prices, spells, _ = universe.make_synthetic_ohlc(n_stocks=120, start="2010-01-01", end="2013-12-31")
    panel = universe.build_top_n_panel(prices[universe.PRICE_COLS], spells, "2011-01-01", "2013-06-28", top_n=60, horizons=(5,))
    dd = tensors.pack_panel(panel, tensors.add_inputs_and_target(panel, "fwd_5"))
    return dd, hybrid.hybrid_data(sequences.build_sequences(prices, dd, panel), dd)


def test_hybrid_inputs_and_output_shapes(data):
    dd, ddh = data
    X, Y, M = ddh.torch("cpu")
    bars, feats = X[torch.arange(4)]
    assert bars.shape == (4, dd.nmax, 60, 6) and feats.shape == (4, dd.nmax, dd.F)
    assert torch.equal(feats, torch.tensor(dd.X[:4]))
    out = hybrid.HybridGRU(dd.F)(X[torch.arange(4)])
    assert out.shape == (4, dd.nmax)


def test_head_is_additive_in_memory_and_features(data):
    """With dropout off, changing only the features moves the score by exactly the feature weights x the change."""
    dd, ddh = data
    m = hybrid.HybridGRU(dd.F).eval()
    X = ddh.torch("cpu")[0]
    bars, feats = X[torch.arange(2)]
    bump = torch.zeros_like(feats); bump[..., 0] = 0.1
    with torch.no_grad():
        diff = m((bars, feats + bump)) - m((bars, feats))
    w0 = m.head.weight[0, m.hidden].item()
    assert torch.allclose(diff, torch.full_like(diff, 0.1 * w0), atol=1e-6)


def test_hybrid_trains_with_the_standard_loop(data):
    dd, ddh = data
    days = np.arange(30, 300)
    model, _ = train.fit(lambda: hybrid.HybridGRU(dd.F), ddh, days, seed=0, hp=train.HP_LESSON1, device="cpu", epochs=1)
    pred = train.predict(model, ddh, np.arange(300, 310), "cpu")
    assert pred.shape == (10, dd.nmax) and np.isfinite(pred).all()


def test_shuffle_moves_only_the_chosen_part(data):
    _, ddh = data
    base = ddh.torch("cpu")[0]
    days = torch.arange(3)
    b0, f0 = base[days]
    b1, f1 = hybrid.Shuffled(base, ddh.valid, "features")[days]
    assert torch.equal(b0, b1) and not torch.equal(f0, f1)
    b2, f2 = hybrid.Shuffled(base, ddh.valid, "bars")[days]
    assert torch.equal(f0, f2) and not torch.equal(b0, b2)
