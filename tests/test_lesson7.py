"""Lesson 7: the wide panel follows the universe rule exactly, the chunked training equals the standard loop,
and fine-tuning can only keep or improve the validation fit."""
import numpy as np
import pandas as pd
import pytest
import torch

from nmg import hybrid, sequences, tensors, train, universe, wide


@pytest.fixture(scope="module")
def market():
    prices, spells, _ = universe.make_synthetic_ohlc(n_stocks=120, start="2010-01-01", end="2013-12-31")
    return prices, spells


@pytest.mark.parametrize("top_n", [60, 500])
def test_memory_light_panel_equals_the_original(market, top_n):
    prices, spells = market
    p = prices[universe.PRICE_COLS]
    a = universe.build_top_n_panel(p, spells, "2011-01-01", "2013-06-28", top_n=top_n, horizons=(5,))
    b = wide.build_panel(p, spells, "2011-01-01", "2013-06-28", top_n=top_n, horizons=(5,))
    pd.testing.assert_frame_equal(a, b[a.columns])
    assert list(a.columns) == list(b.columns)


@pytest.fixture(scope="module")
def data(market):
    prices, spells = market
    panel = universe.build_top_n_panel(prices[universe.PRICE_COLS], spells, "2011-01-01", "2013-06-28", top_n=60, horizons=(5,))
    dd = tensors.pack_panel(panel, tensors.add_inputs_and_target(panel, "fwd_5"))
    return dd, hybrid.hybrid_data(sequences.build_sequences(prices, dd, panel), dd)


def test_chunked_fit_and_predict_equal_the_standard_loop(data):
    dd, ddh = data
    make = lambda: hybrid.HybridGRU(dd.F)
    days, val = np.arange(30, 300), np.arange(310, 400)
    m1, h1 = train.fit(make, ddh, days, seed=3, hp=train.HP_LESSON1, device="cpu", epochs=2, val_days=val)
    m2, h2 = wide.fit(make, ddh, days, seed=3, hp=train.HP_LESSON1, device="cpu", epochs=2, val_days=val)
    for (k, a), (_, b) in zip(m1.state_dict().items(), m2.state_dict().items()):
        assert torch.equal(a, b), k
    np.testing.assert_allclose(h1[["train_ic", "val_ic"]], h2[["train_ic", "val_ic"]], atol=0.01)   # chunked mean vs one mean over days
    te = np.arange(400, 470)
    np.testing.assert_allclose(train.predict(m1, ddh, te, "cpu"), wide.predict(m1, ddh, te, "cpu"), atol=1e-5)


def test_finetune_keeps_the_untouched_network_when_nothing_improves(data):
    dd, ddh = data
    model, _ = train.fit(lambda: hybrid.HybridGRU(dd.F), ddh, np.arange(30, 300), seed=0, hp=train.HP_LESSON1, device="cpu", epochs=1)
    frozen = dict(wide.HP_FINETUNE, lr=0.0, weight_decay=0.0)
    tuned, best_epoch, hist = wide.finetune(model, ddh, np.arange(30, 300), np.arange(310, 400), 0, "cpu", hp=frozen)
    assert best_epoch == 0 and len(hist) >= 2
    for (k, a), (_, b) in zip(model.state_dict().items(), tuned.state_dict().items()):
        assert torch.equal(a, b), k


def test_finetune_never_lowers_validation_ic_and_leaves_the_original_untouched(data):
    dd, ddh = data
    model, _ = train.fit(lambda: hybrid.HybridGRU(dd.F), ddh, np.arange(30, 300), seed=0, hp=train.HP_LESSON1, device="cpu", epochs=1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    hp = dict(wide.HP_FINETUNE, lr=1e-2, max_epochs=3)
    tuned, best_epoch, hist = wide.finetune(model, ddh, np.arange(30, 300), np.arange(310, 400), 0, "cpu", hp=hp)
    assert max(v for _, v in hist) == dict(hist)[best_epoch] and dict(hist)[best_epoch] >= hist[0][1]
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_fingerprint_depends_on_settings_but_not_on_call_order():
    s = {"test_years": (2021, 2022), "seeds": (0, 1)}
    a = wide.fingerprint(s, {2021: 3, 2022: 9}, 1000, (0, 1))
    assert a == wide.fingerprint(s, {2021: 3, 2022: 9}, 1000, (0, 1))
    assert a != wide.fingerprint(s, {2021: 4, 2022: 9}, 1000, (0, 1))
    assert a != wide.fingerprint(s, {2021: 3, 2022: 9}, 1001, (0, 1))


def test_checksum_sees_a_changed_ranking(data):
    dd, ddh = data
    a = wide.checksum(ddh)
    Y = ddh.Y.copy()
    ddh.Y[5, [0, 1]] = ddh.Y[5, [1, 0]]          # two stocks swap ranks on one day
    try:
        assert wide.checksum(ddh) != a
    finally:
        ddh.Y[:] = Y


def test_tuned_checkpoints_follow_their_wide_parent(data, tmp_path):
    """A rerun reloads everything; if a wide network changes, its fine-tuned child is redone, not reused."""
    dd, ddh = data
    year = int(ddh.sessions[-1].year)
    for y in (year,):
        tr, va, te = train.fold_days(ddh, y, 5, "2011-01-01")
        if len(tr) < 50 or len(te) == 0:
            pytest.skip("synthetic window too short for a fold")
    r1 = wide.run(ddh, ddh, {year: 1}, [year], (0,), 5, "2011-01-01", "cpu", str(tmp_path), verbose=False)
    r2 = wide.run(ddh, ddh, {year: 1}, [year], (0,), 5, "2011-01-01", "cpu", str(tmp_path), verbose=False)
    np.testing.assert_array_equal(r1["tuned"], r2["tuned"])
    import os
    os.remove(f"{tmp_path}/wide/fixed_{year}_e1_seed0.pt")
    m = r1["wide_models"][(year, 0)]
    before = wide.weights_hash(m)
    with torch.no_grad():
        next(m.parameters()).add_(0.01)
    train._ckpt_save(f"{tmp_path}/wide/fixed_{year}_e1_seed0.pt", m, None)
    r3 = wide.run(ddh, ddh, {year: 1}, [year], (0,), 5, "2011-01-01", "cpu", str(tmp_path), verbose=False)
    assert wide.weights_hash(r3["wide_models"][(year, 0)]) != before
    saved = torch.load(f"{tmp_path}/tuned/tuned_{year}_seed0.pt", weights_only=False)["history"]
    assert saved["parent"] == wide.weights_hash(r3["wide_models"][(year, 0)])
