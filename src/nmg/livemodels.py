"""The live models: each year's models, trained once by exactly the holdout's recipe, then reused every week.

For a calendar year Y every model is trained on data before Y's validation block (the last 126 sessions of the year
before), as in the walk-forward of the research and the holdout (``notebooks/src/final_holdout.py`` sections 2–5).
Training happens the first time a week of Y is scored (about an hour on a T4 GPU); afterwards the saved networks are
reloaded. The checkpoint folder is keyed by the year and the models' code, not by the data, because the data grow every
week while the training window of a given year does not.
"""
from __future__ import annotations

import hashlib
import inspect
import os

import numpy as np
import torch

from nmg import attention, attention2, final, hybrid, train, trading9 as t9, wide
from nmg.metrics import zscore_days


def models_hash(settings: dict) -> str:
    """Hash of every piece of code that shapes a year's models and their scores (recorded with each weekly run; a change
    for a year that already has decisions is refused unless explicitly allowed)."""
    from imvf.research import features, labels, models as imodels
    from nmg import globalpeers, library, metrics, portfolio, sequences, tensors, universe
    mods = (hybrid, train, wide, attention, attention2, globalpeers, tensors, sequences, library, metrics, universe, t9, final,
            portfolio, features, labels, imodels)
    code = "".join(inspect.getsource(m) for m in mods) + repr(sorted((k, str(v)) for k, v in settings.items())) + repr(t9.HP_K2)
    return hashlib.sha1(code.encode()).hexdigest()[:8]


def year_scores(D: dict, year: int, S: dict, device: str, folder: str, root: str, cache: str, dry_run: bool, synthetic: str,
                end, fwd: np.ndarray, cost: np.ndarray, log=print) -> dict:
    """Scores of every model on the sessions of ``year`` present in the data (NaN elsewhere)."""
    dd, ddh = D["dd"], D["ddh"]
    H, START = final.H, final.TRAIN_START
    ck = f"{folder}/models_{year}_{models_hash(S)}"
    out = {}
    tr, va, te = train.fold_days(dd, year, H, START)

    # ridge-10 (fast; refitted each run, deterministic)
    beta, _ = train.ridge_fit(dd, tr, va, rel_alphas=train.RIDGE_REL_ALPHAS)
    out["ridge-10"] = np.full((dd.D, dd.nmax), np.nan, "float32")
    out["ridge-10"][te] = dd.X[te] @ beta

    # hybrids: epochs on three inner blocks, then the networks
    make = lambda: hybrid.HybridGRU(n_features=ddh.F)
    ep, _, _ = train.choose_epochs(make, ddh, year, H, START, S["seeds_choose"], train.HP_LESSON1, device,
                                   max_epochs=S["max_epochs"]["gru"], checkpoint=f"{ck}/hybrid")
    epochs = {year: ep}
    wf = train.walk_forward_fixed(ddh, H, START, S["seeds"], epochs, train.HP_LESSON1, device, make_model=make,
                                  test_years=[year], tag="hybrid ", checkpoint=f"{ck}/hybrid", ridge=False)
    out["hybrid"] = wf.scores["mlp"]
    log(f"{year}: hybrids ready (epochs {ep})")

    # wide hybrids: reload the fine-tuned networks if all exist, otherwise build the wide data and train
    seeds7 = tuple(S["seeds"][:3])
    paths = [f"{ck}/wide/tuned/tuned_{year}_seed{s}.pt" for s in seeds7]
    if all(os.path.exists(p) for p in paths):
        tuned = {(year, s): train._ckpt_load(p, make, device)[0] for s, p in zip(seeds7, paths)}
        out["wide (tuned)"] = wide._score(tuned, ddh, [year], seeds7, H, START, device)
    else:
        log(f"{year}: training the wide hybrids (first run of the year)")
        ddw, panel_w = final.build_wide(cache, dry_run, synthetic, end, dd.sessions)
        R = wide.run(ddw, ddh, epochs, [year], seeds7, H, START, device, checkpoint=f"{ck}/wide", verbose=False)
        out["wide (tuned)"] = R["tuned"]
        del ddw, panel_w, R
    log(f"{year}: wide hybrids ready")

    # attention-v2 on this year's hybrids
    inputs, prices_a, _ = final.attention_inputs(D, root, cache, dry_run, synthetic)
    run = attention2.run(ddh, wf.models, inputs, [year], S["seeds"], H, START, device, checkpoint=f"{ck}/attention", verbose=False)
    out["attention-v2"] = run["attn"][0]
    del inputs, run, prices_a
    out["stack"] = final.stack([out[m] for m in ("hybrid", "wide (tuned)", "attention-v2")], dd.exists)
    log(f"{year}: attention-v2 and the stack ready")

    # K2: the hybrid's final layer retrained on returns after costs
    exc, prev = t9.clipped_excess(dd, fwd), t9.previous_slots(dd)
    out["K2"] = np.full((dd.D, dd.nmax), np.nan, "float32")
    last, zs = int(te.max()) + 1, []
    for s in S["seeds"]:
        model, path = wf.models[(year, s)], f"{ck}/k2/head_{year}_seed{s}.pt"
        _, prof = attention.encode(model, ddh, device, days=np.arange(max(0, int(tr.min()) - t9.HOLD), last))
        head = torch.nn.Linear(prof.shape[-1], 1)
        if os.path.exists(path):
            head.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state"])
        else:
            book = t9.SmoothBook(prof[:last], dd.exists[:last], exc[:last], cost[:last], prev[:last], device=device)
            head, step, hist = t9.fit_head(model.head, book, tr, va, seed=3000 + s)
            head = head.cpu()
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save({"state": head.state_dict(), "step": step, "history": hist}, path + ".tmp")
            os.replace(path + ".tmp", path)
            del book
        with torch.no_grad():
            zs.append(zscore_days(head(torch.as_tensor(prof[te])).squeeze(-1).numpy(), dd.exists[te]))
    out["K2"][te] = np.nanmean(zs, axis=0)
    log(f"{year}: K2 ready")
    return out
