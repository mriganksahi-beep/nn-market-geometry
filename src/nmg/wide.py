"""Lesson 7: learn from more stocks, then specialise on the ones we trade.

Our networks learn from about 200 stocks a day. The point-in-time Nifty 500 holds about 2.5 times as many,
plausibly with the same short-term patterns. Three arms, all the lesson 4c hybrid architecture:

    base    the lesson 4c hybrids (trained on the top 200), reloaded
    wide    trained on the wide universe (every Nifty 500 member, same selection rule with 500 places),
            for the same number of epochs per test year as lesson 4c (= the same number of gradient steps,
            each averaging over ~2.5x as many stocks), then scored on the top-200 inputs exactly like base
    tuned   each wide network fine-tuned on the top-200 training days (learning rate 1e-4, up to 5 epochs,
            early stopping on the test year's validation block, the untuned network a candidate)

Inputs, ranks, sequence standardisation and the target are computed within each universe's own day
cross-section. Ranks minus 0.5 and cross-sectional z-scores have the same scale in both, so a wide-trained
network reads top-200 inputs on the scale it learned. Nothing that earlier lessons' checkpoints depend on
is modified; this module only reuses their code.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os

import numpy as np
import torch

from nmg import hybrid, sequences, tensors, train, universe
from nmg.metrics import zscore_days

WIDE_N = 500
HP_FINETUNE = dict(lr=1e-4, weight_decay=1e-3, batch_days=16, max_epochs=5, patience=2)


def build_panel(prices, spells, start, end, top_n: int, horizons=(5, 20)):
    """``universe.build_top_n_panel``'s rule and output, with less memory.

    The original joins every row of a stock to every six-month spell the stock was picked in and then filters,
    which multiplies the rows by up to ~26 when nearly every stock is picked every time (the wide universe). Here
    each row is first given the one spell its date falls in, so the join is one-to-one. Same rule, same rows
    (tested against the original); the original is left untouched because lesson 4's checkpoints fingerprint it.
    """
    import pandas as pd
    from imvf.research.features import compute_features
    from imvf.research.labels import forward_returns
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    picks, liq = universe.select_universe(prices, spells, end, top_n)
    df = (compute_features(prices)
          .merge(forward_returns(prices, horizons=horizons, label_end=end)[["stock_id", "date"] + [f"fwd_{h}" for h in horizons]],
                 on=["stock_id", "date"], validate="1:1")
          .merge(liq, on=["stock_id", "date"], validate="1:1"))
    df = df[(df["date"] >= start) & (df["date"] <= end) & df["member"]]
    froms = np.sort(picks["from"].unique())
    k = np.searchsorted(froms, df["date"].to_numpy(), side="right") - 1
    df = df[k >= 0].assign(**{"from": froms[k[k >= 0]]})
    x = df.merge(picks, on=["stock_id", "from"], validate="m:1")
    panel = x[x["date"] < x["until"]].drop(columns=["from", "until", "ranked_on"])
    panel = panel.sort_values(["date", "stock_id"]).reset_index(drop=True)
    assert not panel.duplicated(["date", "stock_id"]).any()
    assert panel["date"].max() <= end, "panel reaches past the development period"
    market = pd.DatetimeIndex(sorted(prices.loc[(prices["date"] >= panel["date"].min()) & (prices["date"] <= end), "date"].unique()))
    assert pd.DatetimeIndex(sorted(panel["date"].unique())).equals(market), "panel sessions differ from market sessions"
    assert (picks["ranked_on"] < picks["from"]).all(), "selection uses same-day information"
    return panel


def load_or_build_panel(cache: str, dry_run: bool, synthetic: str, start: str, h: int, top_n: int = WIDE_N):
    """The wide panel, cached as parquet after the first build (two-stage load on NSE data, as in ``universe``)."""
    import pandas as pd
    from imvf.research.panel import DEV_END
    source = ("synthetic" if synthetic == "basic" else f"synthetic-{synthetic}") if dry_run else "nse"
    path = os.path.join(cache, f"panel_{source}_wide{top_n}_{pd.Timestamp(start):%Y%m%d}_{pd.Timestamp(DEV_END):%Y%m%d}_h{h}-20.parquet")
    if os.path.exists(path):
        print(f"wide panel loaded from cache: {path}")
        return pd.read_parquet(path)
    if dry_run:
        prices, spells = universe.load_market(True, synthetic)[:2]
        prices = prices[universe.PRICE_COLS]
    else:
        light, spells = universe.load_prices(columns=["date", "stock_id", "turnover_inr"])
        ids = universe.select_universe(light, spells, DEV_END, top_n)[0]["stock_id"].unique()
        del light
        prices, _ = universe.load_prices(stock_ids=ids)
        print(f"wide universe rule picks {len(ids)} distinct stocks; building their features")
    panel = build_panel(prices, spells, start, DEV_END, top_n, horizons=(h, 20))
    os.makedirs(cache, exist_ok=True)
    panel.to_parquet(path, index=False)
    print(f"wide panel built and cached: {path}")
    return panel


def load_wide(cache: str, dry_run: bool, synthetic: str, start: str, h: int, sessions) -> tuple:
    """(HybridData, panel) for the wide universe, on the same sessions as the top-200 data."""
    panel = load_or_build_panel(cache, dry_run, synthetic, start, h)
    x = tensors.add_inputs_and_target(panel, label=f"fwd_{h}")
    dd = tensors.attach_ids(tensors.pack_panel(panel, x), panel)
    assert dd.sessions.equals(sessions), "wide and top-200 data must share sessions (the folds are defined on them)"
    prices = universe.load_market(dry_run, synthetic, ohlcv=True, stock_ids=panel["stock_id"].unique())[0]
    ddseq = sequences.build_sequences(prices, dd, panel)
    del prices
    return hybrid.hybrid_data(ddseq, dd), panel


def fingerprint(settings: dict, epochs: dict, n_rows: int, seeds, checksum: tuple = ()) -> str:
    """Checkpoint folder name: the code that builds the inputs and trains, the settings, the wide panel's size and a
    numeric checksum of both universes' targets (numbers, not in-memory hashes, which change across library versions)."""
    from nmg import library, metrics
    code = "".join(inspect.getsource(m) for m in (hybrid, train, universe, tensors, sequences, library, metrics))
    return hashlib.sha1(json.dumps([settings, {str(k): v for k, v in epochs.items()}, int(n_rows), list(seeds),
                                    [round(float(c), 2) for c in checksum], train.HP_LESSON1, HP_FINETUNE, WIDE_N]).encode()
                        + code.encode() + inspect.getsource(inspect.getmodule(fingerprint)).encode()).hexdigest()[:8]


def checksum(*dds) -> tuple:
    """Position-weighted sums of each dataset's targets and inputs: they change if the data are refreshed or rebuilt
    differently (plain sums would not: Gaussian-rank targets and centred ranks sum to about zero every day)."""
    out = []
    for d in dds:
        w = (np.arange(d.D)[:, None] % 97 + 1.0) * (np.arange(d.nmax)[None, :] % 89 + 1.0) / 1e4
        out += [float(np.nansum(d.Y * w)), float(np.nansum(d.X * w[..., None]))]
    return tuple(out)


def weights_hash(model) -> str:
    """Short hash of a network's weights: ties each fine-tuned network to the wide network it started from."""
    h = hashlib.sha1()
    for k, v in model.state_dict().items():
        h.update(k.encode() + v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:12]


CHUNK = 32          # days scored at once outside training (memory: 500 stocks x 60 bars per day)


def predict(model, dd, days, device: str) -> np.ndarray:
    """``train.predict`` in chunks of days (same values, a fraction of the memory)."""
    X, _, _ = dd.torch(device)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(days), CHUNK):
            out.append(model(X[torch.as_tensor(days[i:i + CHUNK], device=device)]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, dd.nmax), "float32")


def _mean_ic(model, X, Y, M, days: torch.Tensor) -> float:
    """``train.fast_mean_ic`` over ``days``, scored in chunks (the mean of daily correlations is unchanged)."""
    model.eval()
    vals = []
    with torch.no_grad():
        for i in range(0, len(days), CHUNK):
            d = days[i:i + CHUNK]
            vals.append(train.fast_mean_ic(model(X[d]), Y[d], M[d]) * len(d))
    return float(np.sum(vals) / len(days))


def fit(make_model, dd, train_days, seed: int, hp: dict, device: str, epochs: int, val_days=None, monitor_size: int = 300):
    """``train.fit`` (no early stopping) with its two evaluations chunked: identical training (same seed, same
    batches, same updates), so the networks are the ones ``train.fit`` would produce, without its memory peak."""
    X, Y, M = dd.torch(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    mon = torch.as_tensor(rng.choice(train_days, size=min(monitor_size, len(train_days)), replace=False), device=device)
    val = None if val_days is None else torch.as_tensor(val_days, device=device)
    history = []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train_days)
        for b in range(0, len(order), hp["batch_days"]):
            idx = torch.as_tensor(order[b:b + hp["batch_days"]], device=device)
            loss = train.ic_loss(model(X[idx]), Y[idx], M[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        history.append((epoch + 1, _mean_ic(model, X, Y, M, mon), _mean_ic(model, X, Y, M, val) if val is not None else np.nan))
    train._check_finite(model)
    import pandas as pd
    return model, pd.DataFrame(history, columns=["epoch", "train_ic", "val_ic"])


def walk_forward(dd, h: int, train_start, seeds, epochs_by_year: dict, device: str, make_model, years, checkpoint: str,
                 verbose: bool = True) -> dict:
    """``train.walk_forward_fixed`` for networks only, with the chunked ``fit``; resumable from checkpoints."""
    import time
    models = {}
    for year in years:
        t0 = time.time()
        tr, va, _ = train.fold_days(dd, year, h, train_start)
        for s in seeds:
            path = f"{checkpoint}/fixed_{year}_e{epochs_by_year[year]}_seed{s}.pt"
            models[(year, s)] = train._train_or_load(
                path, make_model, device, lambda: fit(make_model, dd, tr, s, train.HP_LESSON1, device, epochs_by_year[year], val_days=va))[0]
        if verbose:
            print(f"wide {year}: {len(seeds)} networks x {epochs_by_year[year]} epochs on {len(tr)} days ({time.time() - t0:.0f}s)", flush=True)
    return models


def finetune(model, dd, train_days, val_days, seed: int, device: str, hp: dict = HP_FINETUNE):
    """Continue training a copy of ``model`` on ``dd``; keep the best validation epoch (epoch 0 = untouched)."""
    X, Y, M = dd.torch(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = copy.deepcopy(model).to(device)
    val = torch.as_tensor(val_days, device=device)
    val_ic = lambda: _mean_ic(model, X, Y, M, val)

    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    best, wait = val_ic(), 0
    best_state, best_epoch, history = copy.deepcopy(model.state_dict()), 0, [(0, best)]
    for epoch in range(1, hp["max_epochs"] + 1):
        model.train()
        order = rng.permutation(train_days)
        for b in range(0, len(order), hp["batch_days"]):
            idx = torch.as_tensor(order[b:b + hp["batch_days"]], device=device)
            loss = train.ic_loss(model(X[idx]), Y[idx], M[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = val_ic()
        history.append((epoch, v))
        if v > best:
            best, wait, best_epoch = v, 0, epoch
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    train._check_finite(model)
    return model, best_epoch, history


def _score(models: dict, ddh, years, seeds, h: int, train_start, device: str):
    """Ensemble score on ``ddh``'s test days: the mean of each network's day-standardised scores."""
    out = np.full((ddh.D, ddh.nmax), np.nan, "float32")
    for year in years:
        te = train.fold_days(ddh, year, h, train_start)[2]
        out[te] = np.nanmean([zscore_days(predict(models[(year, s)], ddh, te, device), ddh.exists[te])
                              for s in seeds], axis=0)
    return out


def run(ddw, ddh, epochs: dict, years, seeds, h: int, train_start, device: str, checkpoint: str, verbose: bool = True) -> dict:
    """Train (or reload) the wide networks, fine-tune them on the top 200, and score both arms on the top 200."""
    make = lambda: hybrid.HybridGRU(n_features=ddw.F)
    assert ddw.F == ddh.F and ddw.sessions.equals(ddh.sessions)
    wide_models = walk_forward(ddw, h, train_start, seeds, epochs, device, make, years, f"{checkpoint}/wide", verbose)
    tuned, chosen = {}, []
    for year in years:
        tr, va, _ = train.fold_days(ddh, year, h, train_start)
        for s in seeds:
            path = f"{checkpoint}/tuned/tuned_{year}_seed{s}.pt"
            parent = weights_hash(wide_models[(year, s)])
            got = train._ckpt_load(path, make, device)
            if got is not None and got[1].get("parent") != parent:
                print(f"tuned {year} seed {s}: saved network was fine-tuned from a different wide network; fine-tuning again")
                got = None
            if got is None:
                model, best_epoch, hist = finetune(wide_models[(year, s)], ddh, tr, va, 2000 + s, device)
                train._ckpt_save(path, model, {"best_epoch": best_epoch, "history": hist, "parent": parent})
            else:
                model, info = got
                best_epoch, hist = info["best_epoch"], info["history"]
            tuned[(year, s)] = model
            chosen.append({"test_year": year, "seed": s, "fine_tune_epochs": best_epoch,
                           "val_ic_untuned": hist[0][1], "val_ic_tuned": max(v for _, v in hist)})
        if verbose:
            print(f"tuned {year}: fine-tuning epochs kept {[c['fine_tune_epochs'] for c in chosen if c['test_year'] == year]}")
    return dict(wide=_score(wide_models, ddh, years, seeds, h, train_start, device),
                tuned=_score(tuned, ddh, years, seeds, h, train_start, device),
                wide_models=wide_models, tuned_models=tuned, chosen=chosen)


def ensemble(seed_scores: dict, seeds, days, shape) -> np.ndarray:
    """Mean of the chosen seeds' (already day-standardised) scores, on ``days`` only."""
    out = np.full(shape, np.nan, "float32")
    out[days] = np.nanmean([seed_scores[s][days] for s in seeds], axis=0)
    return out
