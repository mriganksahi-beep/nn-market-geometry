"""Rebuild lesson 4's inputs and predictions from its saved models, for the lessons that build on it.

Lesson 4 saved every trained model under a folder named by a fingerprint of the code and settings that
trained it. This module recomputes that fingerprint exactly as the lesson 4 notebook did, so the same
folder is found and every model reloads instead of retraining. If anything that the fingerprint covers
has changed, the folder will not match and the models retrain (slow, but never silently stale).

Only the inputs needed are rebuilt: the ten features and the 60-day sequences (the 158-feature library
is skipped unless asked for). Nothing here changes a model, a setting or a test from lesson 4.
"""
from __future__ import annotations

import hashlib
import inspect
import json

import numpy as np
import pandas as pd

from nmg import library, models, sequences, tensors, train, universe

H, TRAIN_START, TOP_N = 5, "2011-01-01", 200


def settings(dry_run: bool) -> dict:
    """Lesson 4's settings (the dry run's are shortened), exactly as in its notebook."""
    if dry_run:
        return dict(test_years=(2021, 2022, 2023), seeds_choose=(0,), seeds=(0, 1), max_epochs={"mlp": 15, "gru": 12})
    return dict(test_years=train.TEST_YEARS, seeds_choose=(0, 1), seeds=(0, 1, 2, 3, 4), max_epochs={"mlp": 30, "gru": 20})


def fingerprint(dry_run: bool) -> str:
    s = settings(dry_run)
    return hashlib.sha1(json.dumps([H, TRAIN_START, TOP_N, train.HP_LESSON1, train.LGBM_QLIB, s["max_epochs"],
                                    s["seeds_choose"]]).encode()
                        + "".join(inspect.getsource(m) for m in (library, sequences, models, train, universe)).encode()
                        ).hexdigest()[:8]


def load(cache: str, dry_run: bool, synthetic: str, lesson4_out: str, device: str = "cpu") -> dict:
    """Panel, packed data and the test-period predictions of ridge-10 and gru-seq (reloaded, not retrained)."""
    s = settings(dry_run)
    ckpt = f"{lesson4_out}/checkpoints_{fingerprint(dry_run)}"
    panel = universe.load_or_build_panel(cache, dry_run, start=TRAIN_START, top_n=TOP_N, horizons=(H, 20), synthetic=synthetic)
    stocks = panel["stock_id"].unique()
    x10 = tensors.add_inputs_and_target(panel, label=f"fwd_{H}")
    dd10 = tensors.attach_ids(tensors.pack_panel(panel, x10), panel)
    prices = universe.load_market(dry_run, synthetic, ohlcv=True, stock_ids=stocks)[0]
    ddseq = sequences.build_sequences(prices, dd10, panel)
    del prices

    scores = {"ridge-10": np.full((dd10.D, dd10.nmax), np.nan, "float32")}
    for year in s["test_years"]:
        tr, va, te = train.fold_days(dd10, year, H, TRAIN_START)
        beta, _ = train.ridge_fit(dd10, tr, va, rel_alphas=train.RIDGE_REL_ALPHAS)
        scores["ridge-10"][te] = dd10.X[te] @ beta

    make = lambda: models.SeqGRU(len(sequences.FIELDS), 32, 1, 0.2)
    epochs = {}
    for year in s["test_years"]:
        epochs[year], _, _ = train.choose_epochs(make, ddseq, year, H, TRAIN_START, s["seeds_choose"], train.HP_LESSON1,
                                                 device, max_epochs=s["max_epochs"]["gru"], checkpoint=f"{ckpt}/gru")
    wf = train.walk_forward_fixed(ddseq, H, TRAIN_START, s["seeds"], epochs, train.HP_LESSON1, device, make_model=make,
                                  test_years=s["test_years"], tag="gru ", checkpoint=f"{ckpt}/gru", ridge=False)
    scores["gru-seq"] = wf.scores["mlp"]
    test = np.flatnonzero(dd10.sessions.year.isin(s["test_years"]))
    top100 = dd10.pack(panel["sel_rank"].to_numpy() <= 100, fill=0).astype(bool)
    return dict(panel=panel, dd=dd10, ddseq=ddseq, scores=scores, test=test, top100=top100, epochs=epochs,
                checkpoints=ckpt, settings=s, dry_run=dry_run)


def hybrid_fingerprint(dry_run: bool) -> str:
    """The checkpoint fingerprint the lesson 4c notebook computed for its hybrids."""
    from nmg import hybrid
    s = settings(dry_run)
    return hashlib.sha1(json.dumps([H, TRAIN_START, train.HP_LESSON1, s["max_epochs"]["gru"], s["seeds_choose"], s["seeds"]]).encode()
                        + inspect.getsource(hybrid).encode() + inspect.getsource(train).encode()).hexdigest()[:8]


def load_hybrids(L: dict, lesson4c_out: str, device: str = "cpu"):
    """Lesson 4c's trained hybrids (reloaded from their checkpoints, not retrained): (HybridData, WalkForward, epochs, folder)."""
    from nmg import hybrid
    s, dd = L["settings"], L["dd"]
    ddh = hybrid.hybrid_data(L["ddseq"], dd)
    ckpt = f"{lesson4c_out}/checkpoints_{hybrid_fingerprint(L['dry_run'])}"
    make = lambda: hybrid.HybridGRU(n_features=ddh.F)
    epochs = {}
    for year in s["test_years"]:
        epochs[year], _, _ = train.choose_epochs(make, ddh, year, H, TRAIN_START, s["seeds_choose"], train.HP_LESSON1, device,
                                                 max_epochs=s["max_epochs"]["gru"], checkpoint=ckpt)
    wf = train.walk_forward_fixed(ddh, H, TRAIN_START, s["seeds"], epochs, train.HP_LESSON1, device, make_model=make,
                                  test_years=s["test_years"], tag="hybrid ", checkpoint=ckpt, ridge=False)
    return ddh, wf, epochs, ckpt


def lesson5_fingerprint(dry_run: bool, hybrid_folder: str, industry_code) -> str:
    """The checkpoint fingerprint the lesson 5 notebook computed for its relational layers."""
    from nmg import attention
    s = settings(dry_run)
    return hashlib.sha1(json.dumps([H, TRAIN_START, attention.HP_RELATIONAL, list(s["test_years"]), list(s["seeds"]), hybrid_folder]).encode()
                        + inspect.getsource(attention).encode() + inspect.getsource(train).encode()
                        + industry_code.tobytes()).hexdigest()[:8]
