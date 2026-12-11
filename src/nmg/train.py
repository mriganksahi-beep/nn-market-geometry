"""Training: the loop for networks, closed-form ridge, and the walk-forward driver.

Walk-forward (docs/PLAN.md): one model per test year 2016-2023, expanding window from
``train_start``, a 126-session validation block before each test year, labels purged at
both boundaries. Window bounds come from imvf's ``make_window`` and the purge is asserted
by imvf's ``split_masks``, the same code that produced the paper's results.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from imvf.research.models import RIDGE_ALPHAS, make_window, split_masks

from nmg.metrics import daily_ic, ic_loss, zscore_days
from nmg.models import MLP
from nmg.tensors import DayData

TEST_YEARS = tuple(range(2016, 2024))
HP_LESSON1 = dict(hidden=32, dropout=0.2, lr=1e-3, weight_decay=1e-3, batch_days=16, max_epochs=60, patience=8)


def predict(model, dd: DayData, days, device: str) -> np.ndarray:
    X, _, _ = dd.torch(device)
    model.eval()
    with torch.no_grad():
        return model(X[torch.as_tensor(days, device=device)]).cpu().numpy()


def mean_ic(dd: DayData, days, values) -> float:
    return float(np.nanmean(daily_ic(dd.fill(days, values), dd.Y, dd.labelled, dd.sessions, days=days)))


def train_network(make_model, dd: DayData, train_days, val_days, seed: int, hp: dict, device: str):
    """Train one network; keep the epoch with the best validation IC (early stopping).

    Each epoch: shuffle the training days, cut them into batches of days, and for each batch
    score every stock -> loss -> backward() (each weight's share of the blame) -> step()
    (move every weight a little downhill). Returns the model and its learning curve.
    """
    X, Y, M = dd.torch(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    monitor = rng.choice(train_days, size=min(300, len(train_days)), replace=False)   # for the learning curve
    best, best_state, wait, history = -np.inf, None, 0, []
    for epoch in range(hp["max_epochs"]):
        model.train()
        order = rng.permutation(train_days)
        for b in range(0, len(order), hp["batch_days"]):
            idx = torch.as_tensor(order[b:b + hp["batch_days"]], device=device)
            loss = ic_loss(model(X[idx]), Y[idx], M[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch == 0:
            first_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        tr_ic = mean_ic(dd, monitor, predict(model, dd, monitor, device))
        va_ic = mean_ic(dd, val_days, predict(model, dd, val_days, device))
        history.append((epoch, tr_ic, va_ic))
        if va_ic > best:
            best, wait = va_ic, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= hp["patience"]:
                break
    model.load_state_dict(best_state)
    model.first_epoch_state = first_state          # kept for lesson 2's paired test of early stopping
    _check_finite(model)
    return model, pd.DataFrame(history, columns=["epoch", "train_ic", "val_ic"])


def _check_finite(model):
    """A network whose weights became NaN would silently drop out of an ensemble average; fail loudly instead."""
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("network weights are not finite (training diverged)")


RIDGE_REL_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)    # lesson 4: penalty as a share of the number of training rows


def ridge_fit(dd: DayData, train_days, val_days, alphas=RIDGE_ALPHAS, rel_alphas=None):
    """Closed-form ridge on the same inputs and target; alpha chosen by validation IC (as in the paper).

    With ``rel_alphas`` the candidate penalties are those shares of the number of training rows. Inputs are
    ranks minus 0.5, so each diagonal entry of X'X is about rows / 12; a fixed grid up to 1,000 is then
    almost no penalty on a decade of 200 stocks, which matters once there are 158 nearly collinear inputs.

    The cross-products are accumulated a block of days at a time, so 158 inputs over a decade of
    days never need a full copy of the training matrix in memory.
    """
    F = dd.F
    n, sx, sy, sxx, sxy = 0, np.zeros(F), 0.0, np.zeros((F, F)), np.zeros(F)
    train_days = np.asarray(train_days)
    for b in range(0, len(train_days), 250):
        ch = train_days[b:b + 250]
        m = dd.labelled[ch]
        X, y = dd.X[ch][m].astype("float64"), dd.Y[ch][m].astype("float64")
        n, sx, sy = n + len(y), sx + X.sum(0), sy + y.sum()
        sxx, sxy = sxx + X.T @ X, sxy + X.T @ y
    xm, ym = sx / n, sy / n
    G, g = sxx - n * np.outer(xm, xm), sxy - n * xm * ym
    if rel_alphas is not None:
        alphas = [r * n for r in rel_alphas]
    best = None
    for a in alphas:
        beta = np.linalg.solve(G + a * np.eye(F), g)
        ic = mean_ic(dd, val_days, dd.X[val_days] @ beta)
        if best is None or ic > best[1]:
            best = (beta, ic, a)
    return best[0], best[2]


def fold_days(dd: DayData, year: int, h: int, train_start) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train / validation / test day indices for one test year (purge asserted by imvf)."""
    w = make_window(dd.sessions, year, h)
    masks = split_masks(np.arange(dd.D), w)
    first = dd.sessions.searchsorted(pd.Timestamp(train_start))
    tr = np.flatnonzero(masks["train"] & (np.arange(dd.D) >= first))
    return tr, np.flatnonzero(masks["val"]), np.flatnonzero(masks["test"])


@dataclass
class WalkForward:
    scores: dict          # name -> (D, N) scores on the test days
    models: dict          # (test_year, seed) -> trained network
    ridge: dict           # test_year -> ridge coefficients
    histories: pd.DataFrame
    windows: pd.DataFrame
    test_days: np.ndarray


# ---------------------------------------------------------------------------------------
# Checkpoints: every trained network is saved as soon as it finishes, so a run that is
# interrupted (e.g. a Colab disconnect) resumes where it stopped when it is started again.
# ---------------------------------------------------------------------------------------

def _ckpt_load(path, make_model, device):
    import os
    if path is None or not os.path.exists(path):
        return None
    saved = torch.load(path, map_location=device, weights_only=False)
    model = make_model().to(device)
    model.load_state_dict(saved["state"])
    if saved.get("first") is not None:
        model.first_epoch_state = saved["first"]
    return model, saved["history"]


def _ckpt_save(path, model, history):
    import os
    if path is None:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"state": model.state_dict(), "first": getattr(model, "first_epoch_state", None), "history": history}, tmp)
    os.replace(tmp, path)                       # a disconnect mid-write never leaves a half-written checkpoint


def _train_or_load(path, make_model, device, train_fn):
    got = _ckpt_load(path, make_model, device)
    if got is not None:
        return got[0], got[1], True
    model, hist = train_fn()
    _ckpt_save(path, model, hist)
    return model, hist, False


def walk_forward(dd: DayData, h: int, train_start, seeds, hp=HP_LESSON1, device: str = "cpu",
                 make_model=None, test_years=TEST_YEARS, tag: str = "", checkpoint: str | None = None) -> WalkForward:
    """Ridge and an ensemble of networks (one per seed), retrained for each test year."""
    make_model = make_model or (lambda: MLP(dd.F, hp["hidden"], hp["dropout"]))
    scores = {"ridge": np.full((dd.D, dd.nmax), np.nan, "float32"), "mlp": np.full((dd.D, dd.nmax), np.nan, "float32")}
    models, ridges, histories, windows = {}, {}, [], []
    for year in test_years:
        tr, va, te = fold_days(dd, year, h, train_start)
        beta, alpha = ridge_fit(dd, tr, va)
        scores["ridge"][te] = dd.X[te] @ beta
        ridges[year] = beta
        ens, epochs = [], []
        for seed in seeds:
            path = None if checkpoint is None else f"{checkpoint}/early_stop_{year}_seed{seed}.pt"
            model, hist, _ = _train_or_load(path, make_model, device,
                                            lambda: train_network(make_model, dd, tr, va, seed, hp, device))
            ens.append(zscore_days(predict(model, dd, te, device), dd.exists[te]))
            histories.append(hist.assign(test_year=year, seed=seed))
            models[(year, seed)] = model
            epochs.append(len(hist))
        scores["mlp"][te] = np.nanmean(ens, axis=0)
        windows.append({"test_year": year, "train_days": len(tr), "train_from": str(dd.sessions[tr[0]].date()),
                        "train_to": str(dd.sessions[tr[-1]].date()), "val_days": len(va), "test_days": len(te),
                        "ridge_alpha": alpha, "epochs": epochs})
        print(f"{tag}{year}: trained on {len(tr)} days ({dd.sessions[tr[0]].date()} → {dd.sessions[tr[-1]].date()}), "
              f"ridge alpha {alpha:g}, network epochs {epochs}")
    test_days = np.flatnonzero(dd.sessions.year.isin(test_years))
    return WalkForward(scores, models, ridges, pd.concat(histories, ignore_index=True), pd.DataFrame(windows), test_days)


# ---------------------------------------------------------------------------------------
# Lesson 2: fixed-epoch training, epochs chosen on several inner validation blocks, and
# large ensembles. Early stopping on one 126-day block chose epochs largely by chance.
# ---------------------------------------------------------------------------------------

def fast_mean_ic(score: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean daily Spearman IC computed on tensors (ranks via argsort), for monitoring during training.

    Matches daily_ic up to ties; the reported results always use daily_ic.
    """
    big = torch.finfo(score.dtype).max
    rs = torch.where(mask, score, torch.full_like(score, big)).argsort(1).argsort(1).float()
    rt = torch.where(mask, target, torch.full_like(target, big)).argsort(1).argsort(1).float()
    return float(-ic_loss(rs, rt, mask, min_names=50))


def fit(make_model, dd: DayData, train_days, seed: int, hp: dict, device: str, epochs: int,
        val_days=None, early_stop: bool = False, patience: int = 8, monitor_size: int = 300):
    """Train for ``epochs`` epochs (or until early stopping), recording IC after every epoch.

    Returns (model, history). With early_stop the best validation epoch is restored; otherwise
    the model after the last epoch is returned.
    """
    X, Y, M = dd.torch(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    mon = torch.as_tensor(rng.choice(train_days, size=min(monitor_size, len(train_days)), replace=False), device=device)
    val = None if val_days is None else torch.as_tensor(val_days, device=device)
    best, best_state, wait, history = -np.inf, None, 0, []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(train_days)
        for b in range(0, len(order), hp["batch_days"]):
            idx = torch.as_tensor(order[b:b + hp["batch_days"]], device=device)
            loss = ic_loss(model(X[idx]), Y[idx], M[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            tr_ic = fast_mean_ic(model(X[mon]), Y[mon], M[mon])
            va_ic = fast_mean_ic(model(X[val]), Y[val], M[val]) if val is not None else np.nan
        history.append((epoch + 1, tr_ic, va_ic))
        if early_stop:
            if va_ic > best:
                best, wait = va_ic, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
    if early_stop:
        model.load_state_dict(best_state)
    _check_finite(model)
    return model, pd.DataFrame(history, columns=["epoch", "train_ic", "val_ic"])


def choose_epochs(make_model, dd: DayData, year: int, h: int, train_start, seeds, hp: dict, device: str,
                  max_epochs: int = 30, n_blocks: int = 3, smooth: int = 3, checkpoint: str | None = None):
    """Number of epochs for the model that will predict ``year``, chosen on ``n_blocks`` inner blocks.

    Block k is the 126-session validation block before year - k (k = 0 .. n_blocks-1), each with
    a network trained only on data before it (purged). The validation curves of all blocks and
    seeds are averaged, smoothed over ``smooth`` epochs, and the best epoch is chosen. Every
    block lies before ``year``, so nothing from the test year is used.
    """
    curves = []
    for k in range(n_blocks):
        tr, va, _ = fold_days(dd, year - k, h, train_start)
        for seed in seeds:
            # a block's curve does not depend on which test year it serves, so it is trained once and reused
            path = None if checkpoint is None else f"{checkpoint}/inner_block{year - k}_seed{seed}_max{max_epochs}.pt"
            _, hist, _ = _train_or_load(path, make_model, device,
                                        lambda: fit(make_model, dd, tr, 1000 + seed, hp, device, max_epochs, val_days=va))
            curves.append(hist.assign(block=year - k, seed=seed))
    curves = pd.concat(curves, ignore_index=True)
    mean_curve = curves.groupby("epoch")["val_ic"].mean()
    smoothed = mean_curve.rolling(smooth, center=True, min_periods=1).mean()
    return int(smoothed.idxmax()), curves, smoothed


def walk_forward_fixed(dd: DayData, h: int, train_start, seeds, epochs_by_year: dict, hp: dict, device: str = "cpu",
                       make_model=None, test_years=TEST_YEARS, tag: str = "", checkpoint: str | None = None,
                       ridge: bool = True) -> WalkForward:
    """Like walk_forward, but every network trains for a fixed number of epochs per test year.

    Keeps each seed's standardised scores (``seed_scores``) so ensembles of any size can be formed.
    With ``ridge=False`` no ridge is fitted (inputs that are not a feature matrix, e.g. sequences).
    """
    make_model = make_model or (lambda: MLP(dd.F, hp["hidden"], hp["dropout"]))
    blank = lambda: np.full((dd.D, dd.nmax), np.nan, "float32")
    scores, seed_scores = {"ridge": blank(), "mlp": blank()}, {s: blank() for s in seeds}
    models, ridges, histories, windows = {}, {}, [], []
    for year in test_years:
        tr, va, te = fold_days(dd, year, h, train_start)
        alpha = None
        if ridge:
            beta, alpha = ridge_fit(dd, tr, va)
            scores["ridge"][te] = dd.X[te] @ beta
            ridges[year] = beta
        for seed in seeds:
            path = None if checkpoint is None else f"{checkpoint}/fixed_{year}_e{epochs_by_year[year]}_seed{seed}.pt"
            model, hist, _ = _train_or_load(path, make_model, device,
                                            lambda: fit(make_model, dd, tr, seed, hp, device, epochs_by_year[year], val_days=va))
            seed_scores[seed][te] = zscore_days(predict(model, dd, te, device), dd.exists[te])
            histories.append(hist.assign(test_year=year, seed=seed))
            models[(year, seed)] = model
        scores["mlp"][te] = np.nanmean([seed_scores[s][te] for s in seeds], axis=0)
        windows.append({"test_year": year, "train_days": len(tr), "epochs": epochs_by_year[year], "ridge_alpha": alpha})
        print(f"{tag}{year}: {len(seeds)} networks x {epochs_by_year[year]} epochs on {len(tr)} days")
    test_days = np.flatnonzero(dd.sessions.year.isin(test_years))
    wf = WalkForward(scores, models, ridges, pd.concat(histories, ignore_index=True), pd.DataFrame(windows), test_days)
    wf.seed_scores = seed_scores
    return wf


# ---------------------------------------------------------------------------------------
# Lesson 4: LightGBM with Qlib's published Alpha158 settings.
# ---------------------------------------------------------------------------------------

# Qlib examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml. Qlib passes "subsample"
# without a bagging frequency, which LightGBM ignores; it is passed the same way here.
LGBM_QLIB = dict(objective="regression", learning_rate=0.2, num_leaves=210, max_depth=8, lambda_l1=205.6999,
                 lambda_l2=580.9768, colsample_bytree=0.8879, subsample=0.8789, verbosity=-1, seed=0)


def lgbm_walk_forward(dd: DayData, h: int, train_start, params=LGBM_QLIB, test_years=TEST_YEARS, rounds: int = 1000,
                      early: int = 50, tag: str = "", checkpoint: str | None = None):
    """One LightGBM per test year on the same inputs, target and windows as ridge.

    Early stopping on the validation block's squared error, as Qlib does. Returns (scores, importance, info):
    importance is the total gain per input per year.
    """
    import os
    import lightgbm as lgb
    scores = np.full((dd.D, dd.nmax), np.nan, "float32")
    imps, info = [], []
    for year in test_years:
        tr, va, te = fold_days(dd, year, h, train_start)
        path = None if checkpoint is None else f"{checkpoint}/lgbm{tag}_{year}.txt"
        if path and os.path.exists(path):
            booster = lgb.Booster(model_file=path)
        else:
            mtr, mva = dd.labelled[tr], dd.labelled[va]
            dtr = lgb.Dataset(dd.X[tr][mtr], dd.Y[tr][mtr], feature_name=list(dd.x_cols), free_raw_data=True)
            dva = lgb.Dataset(dd.X[va][mva], dd.Y[va][mva], reference=dtr)
            booster = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(early, verbose=False)])
            if path:
                os.makedirs(checkpoint, exist_ok=True)
                booster.save_model(path + ".tmp", num_iteration=booster.best_iteration)
                os.replace(path + ".tmp", path)
        best = booster.best_iteration if booster.best_iteration > 0 else None
        pred = booster.predict(dd.X[te].reshape(-1, dd.F), num_iteration=best).reshape(len(te), dd.nmax)
        scores[te] = np.where(dd.exists[te], pred, np.nan)
        imps.append(pd.Series(booster.feature_importance("gain", iteration=best), index=dd.x_cols, name=year))
        info.append({"test_year": year, "rounds": booster.current_iteration() if best is None else best})
        print(f"lgbm{tag} {year}: {info[-1]['rounds']} rounds on {len(tr)} days")
    return scores, pd.concat(imps, axis=1), pd.DataFrame(info)
