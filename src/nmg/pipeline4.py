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


def lesson5b_fingerprint(dry_run: bool, hybrid_folder: str, industry_code, group_code, gresp, comove, raw) -> str:
    """The checkpoint fingerprint the lesson 5b notebook computed for its v2 relational layers."""
    import pandas as pd
    import nmg.metrics
    from nmg import attention, attention2, globalpeers
    s = settings(dry_run)
    return hashlib.sha1(json.dumps([H, TRAIN_START, attention.HP_RELATIONAL, list(s["test_years"]), list(s["seeds"]), hybrid_folder]).encode()
                        + inspect.getsource(attention2).encode() + inspect.getsource(globalpeers).encode() + inspect.getsource(train).encode()
                        + inspect.getsource(attention).encode() + inspect.getsource(nmg.metrics).encode()
                        + industry_code.tobytes() + group_code.tobytes() + gresp.tobytes() + comove.tobytes()
                        + pd.util.hash_pandas_object(raw.fillna(0)).values.tobytes()).hexdigest()[:8]


def load_attention_v2(L: dict, ddh, hybrids: dict, hybrid_folder: str, root: str, cache: str, lesson5b_out: str,
                      synthetic: str, device: str = "cpu") -> dict:
    """Lesson 5b's attention-v2 test predictions, reloaded (not retrained) by rebuilding exactly its inputs.
    Returns scores plus the prices (adjusted close, traded value) of the panel's stocks for other uses."""
    import numpy as np
    import pandas as pd
    from nmg import attention, attention2, globalpeers
    dd, panel, s, dry_run = L["dd"], L["panel"], L["settings"], L["dry_run"]
    industry = universe.load_industries() if not dry_run else pd.Series("Synthetic", index=panel["stock_id"].unique())
    ind_codes, _ = pd.factorize(industry.dropna())
    codes = pd.Series(ind_codes, index=industry.dropna().index)
    industry_code = dd.pack(panel["stock_id"].map(codes).fillna(-1).to_numpy(), fill=-1).astype(int)
    group_code = attention2.group_codes(panel, dd, pd.read_csv(f"{root}/reference/business_groups.csv"))
    prices = universe.load_market(dry_run, synthetic, stock_ids=panel["stock_id"].unique())[0]
    sessions = pd.DatetimeIndex(sorted(prices["date"].unique()))
    sessions = sessions[sessions >= pd.Timestamp("2009-06-01")]
    rel = globalpeers.relative_wide(prices, panel, sessions)
    raw = globalpeers.synthetic(sessions) if dry_run else globalpeers.fetch(f"{cache}/global_yahoo.parquet")
    m1, gval_s = globalpeers.moves(raw, sessions)
    inputs = dict(industry_code=industry_code, group_code=group_code, comove=globalpeers.comovement(rel, dd, panel),
                  gresp=globalpeers.to_slots(globalpeers.response(rel, m1), rel, dd),
                  gval=gval_s[rel.index.get_indexer(dd.sessions)], r=attention.relative_returns(ddh))
    assert (rel.index.get_indexer(dd.sessions) >= 0).all() and np.isfinite(inputs["gval"]).all()
    fp = lesson5b_fingerprint(dry_run, hybrid_folder, industry_code, group_code, inputs["gresp"], inputs["comove"], raw)
    ckpt = f"{lesson5b_out}/checkpoints_{fp}"
    import glob
    import os
    expected = [f"{t}_{y}_seed{sd}.pt" for t in ("attn", "twin") for y in s["test_years"] for sd in s["seeds"]]
    complete = lambda folder: all(os.path.exists(f"{folder}/{f}") for f in expected)
    verify = False
    if not complete(ckpt):
        # The fingerprint hashes the data's exact in-memory form, which library versions can change without changing any
        # value (e.g. the time unit of a date index). Fall back to the single complete lesson 5b folder, and accept it only
        # if it reproduces lesson 5b's reported accuracy below.
        found = [f for f in sorted(glob.glob(f"{lesson5b_out}/checkpoints_*")) if complete(f)]
        if len(found) != 1:
            raise RuntimeError(f"lesson 5b's saved layers were not found in {ckpt}, and {len(found)} complete lesson 5b "
                               "checkpoint folders exist (need exactly one); refusing to retrain, since a retrained "
                               "attention-v2 would not be the model lesson 5b reported.")
        print(f"fingerprint folder {os.path.basename(ckpt)} not found; using {os.path.basename(found[0])}, to be verified against lesson 5b's results")
        ckpt, verify = found[0], True
    run = attention2.run(ddh, hybrids, inputs, s["test_years"], s["seeds"], H, TRAIN_START, device, checkpoint=ckpt, verbose=False)
    if verify:
        from nmg import evaluate
        reported = pd.read_csv(f"{lesson5b_out}/ic_summary.csv")
        want = reported[(reported["signal"] == "attention-v2") & (reported["universe"] == "top 200")]["mean_ic"].iloc[0]
        test = np.flatnonzero(dd.sessions.year.isin(s["test_years"]))
        got = evaluate.summarize(dd, {"a": run["attn"][0]}, "a", test)["mean_ic"]
        if abs(got - want) > 5e-5:
            raise RuntimeError(f"the reloaded attention-v2 has IC {got:.5f}, but lesson 5b reported {want:.5f}: not the same "
                               "model or not the same inputs; stopping.")
        print(f"verified: reloaded attention-v2 reproduces lesson 5b's IC ({got:.5f} vs reported {want:.5f})")
    run = attention2.run(ddh, hybrids, inputs, s["test_years"], s["seeds"], H, TRAIN_START, device, checkpoint=ckpt, verbose=False)
    return dict(score=run["attn"][0], checkpoints=ckpt, prices=prices, sessions=sessions)
