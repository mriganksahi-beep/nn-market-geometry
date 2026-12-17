"""Lesson 10: three last arrangements before the holdout.

    T1  multi-horizon blend   the hybrid's final layer re-aimed at 20-day returns (everything else frozen), blended
                              50/50 with the 5-day score
    T2  neutralisation        the score's part explained by market beta, size and statistical industries removed
    T3  model stack           equal-weighted average of the hybrid, lesson 7's tuned wide hybrid and attention-v2

Helpers only; the notebook wires them to the reloaded models.
"""
from __future__ import annotations

import copy
import os

import numpy as np
import pandas as pd
import torch

from imvf.research.metrics import BLOCK, N_BOOT, SEED

from nmg import train
from nmg.metrics import zscore_days
from nmg.portfolio import ANNUAL
from nmg.trading9 import net_excess

HP_T1 = dict(lr=1e-3, max_steps=300, check_every=10, patience=5)
RISK = dict(window=250, min_obs=120, every=21, n_pcs=5)


# ---------------------------------------------------------------------------------------------------------------------
# T1: the final layer re-aimed at 20-day returns
# ---------------------------------------------------------------------------------------------------------------------
def fit_horizon_head(head0: torch.nn.Linear, prof: np.ndarray, Y: np.ndarray, M: np.ndarray, train_days, val_days,
                     seed: int, hp=HP_T1, device: str = "cpu"):
    """Retrain a copy of the final layer with the IC loss on target ``Y`` (masked by ``M``); keep the best validation
    check (step 0, the unchanged layer, is a candidate). ``head0`` is never modified."""
    torch.manual_seed(seed)
    head = copy.deepcopy(head0).to(device)
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)
    Ptr, Ytr, Mtr = t(prof[train_days]), t(np.nan_to_num(Y[train_days])), t(M[train_days], torch.bool)
    Pva, Yva, Mva = t(prof[val_days]), t(np.nan_to_num(Y[val_days])), t(M[val_days], torch.bool)
    opt = torch.optim.Adam(head.parameters(), lr=hp["lr"])
    val = lambda: float(train.fast_mean_ic(head(Pva).squeeze(-1), Yva, Mva))
    with torch.no_grad():
        best = val()
    best_state, best_step, wait, history = copy.deepcopy(head.state_dict()), 0, 0, [(0, best)]
    for step in range(1, hp["max_steps"] + 1):
        loss = train.ic_loss(head(Ptr).squeeze(-1), Ytr, Mtr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % hp["check_every"] == 0:
            with torch.no_grad():
                v = val()
            history.append((step, v))
            if v > best:
                best, best_state, best_step, wait = v, copy.deepcopy(head.state_dict()), step, 0
            else:
                wait += 1
                if wait >= hp["patience"]:
                    break
    head.load_state_dict(best_state)
    return head.cpu(), best_step, history


def blend(a: np.ndarray, b: np.ndarray, exists: np.ndarray, w: float = 0.5) -> np.ndarray:
    """Daily re-standardised (1 − w) z(a) + w z(b), NaN where either is missing."""
    z = (1 - w) * zscore_days(a, exists) + w * zscore_days(b, exists)
    return zscore_days(z, exists & np.isfinite(z))


# ---------------------------------------------------------------------------------------------------------------------
# T2: risk exposures and neutralisation
# ---------------------------------------------------------------------------------------------------------------------
def daily_returns(prices: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """(sessions × stocks) simple daily returns of adjusted closes (non-positive prices treated as missing)."""
    p = prices.assign(adj_close=prices["adj_close"].where(prices["adj_close"] > 0))
    close = p.pivot_table(index="date", columns="stock_id", values="adj_close").sort_index()
    return close.pct_change(fill_method=None).reindex(sessions)


def risk_exposures(dd, rets: pd.DataFrame, size: np.ndarray, risk=RISK) -> np.ndarray:
    """(D, N, 2 + n_pcs) exposures [beta, log size, PC2..PC(n_pcs+1) loadings], NaN where unknown.

    Every ``every`` sessions, from the ``window`` sessions up to and including that day (closes known at the signal
    day's close): beta to the equal-weighted average of the day's universe, and loadings on principal components 2..
    of the standardised returns of the stocks with at least ``min_obs`` returns (component 1 is the market). Held for the
    following sessions until the next recomputation, which also happens as soon as a stock joins the universe. Size is
    the day's own log traded value.
    """
    D, N = dd.exists.shape
    k = risk["n_pcs"]
    out = np.full((D, N, 2 + k), np.nan, "float32")
    out[..., 1] = np.where(dd.exists, np.log(np.maximum(size, 1.0)), np.nan)
    sess = dd.sessions
    pos = rets.index.get_indexer(sess)
    cols = {s: i for i, s in enumerate(rets.columns)}
    R = rets.to_numpy()
    last, last_ids = None, set()
    for d in range(D):
        today = {s for s in dd.ids[d] if s is not None}
        if d % risk["every"] == 0 or last is None or not today <= last_ids:
            e = pos[d]
            ids = [s for s in dd.ids[d] if s is not None]
            last_ids = today
            if e < 0:
                last = None
            else:
                win = R[max(0, e - risk["window"] + 1): e + 1][:, [cols[s] for s in ids if s in cols]]
                have = [s for s in ids if s in cols]
                enough = np.isfinite(win).sum(0) >= risk["min_obs"]
                exp = {}
                if enough.sum() > k + 5:
                    W = win[:, enough]
                    mkt = np.nanmean(W, axis=1)
                    okm = np.isfinite(mkt)
                    W, mkt = W[okm], mkt[okm]
                    mu, sd = np.nanmean(W, 0), np.nanstd(W, 0) + 1e-12
                    Z = np.nan_to_num((W - mu) / sd)
                    var_m = np.var(mkt)
                    beta = np.array([np.nanmean((W[:, j] - mu[j]) * (mkt - mkt.mean())) / var_m for j in range(W.shape[1])])
                    _, _, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
                    load = vt[1:k + 1].T                                      # (stocks, k): components 2..k+1
                    for j, s in enumerate(np.array(have)[enough]):
                        exp[s] = np.concatenate([[beta[j]], load[j]])
                last = exp
        if last:
            for j, s in enumerate(dd.ids[d]):
                if s is not None and s in last and dd.exists[d, j]:
                    v = last[s]
                    out[d, j, 0] = v[0]
                    out[d, j, 2:] = v[1:]
    return out


def neutralise(score: np.ndarray, exposures: np.ndarray, exists: np.ndarray) -> np.ndarray:
    """Each day: residual of the standardised score on [1, exposures] across stocks with all exposures, rescaled to
    those stocks' own mean and spread of the score (others keep their standardised score), then re-standardised."""
    z = zscore_days(score, exists)
    out = z.copy()
    for d in range(z.shape[0]):
        ok = exists[d] & np.isfinite(z[d]) & np.isfinite(exposures[d]).all(1)
        if ok.sum() <= exposures.shape[-1] + 10:
            continue
        X = exposures[d, ok].astype("float64")
        X = (X - X.mean(0)) / (X.std(0) + 1e-12)
        X = np.column_stack([np.ones(len(X)), X])
        beta, *_ = np.linalg.lstsq(X, z[d, ok].astype("float64"), rcond=None)
        resid = z[d, ok] - X @ beta
        # back to the covered stocks' own mean and spread, so stocks without exposures (kept at their raw z) are not
        # over- or under-represented at the extremes after the merge
        out[d, ok] = (resid - resid.mean()) / (resid.std() + 1e-12) * z[d, ok].std() + z[d, ok].mean()
    return zscore_days(out, exists & np.isfinite(out))


def sharpe(x: np.ndarray) -> float:
    """Annualised Sharpe of daily cohort returns (as ``portfolio.summarize_portfolio``)."""
    return float(np.mean(x) / (np.std(x, ddof=1) + 1e-12) * np.sqrt(ANNUAL))


def sharpe_diff(a: pd.DataFrame, b: pd.DataFrame, alpha: float = 0.05, block: int = BLOCK, n_boot: int = N_BOOT,
                seed: int = SEED) -> dict:
    """Sharpe(net excess of a) − Sharpe(net excess of b) on common dates, paired circular block bootstrap."""
    x, y = net_excess(a), net_excess(b)
    common = x.index.intersection(y.index)
    v = np.column_stack([x[common].to_numpy(), y[common].to_numpy()])
    v = v[np.isfinite(v).all(1)]
    n = len(v)
    rng = np.random.default_rng(seed)
    ext = np.concatenate([v, v[:block]])
    stats = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, int(np.ceil(n / block)))
        s = np.concatenate([ext[t:t + block] for t in starts])[:n]
        stats[i] = sharpe(s[:, 0]) - sharpe(s[:, 1])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return {"diff": sharpe(v[:, 0]) - sharpe(v[:, 1]), "ci_low": float(lo), "ci_high": float(hi), "days": n,
            "sharpe_a": sharpe(v[:, 0]), "sharpe_b": sharpe(v[:, 1])}


# ---------------------------------------------------------------------------------------------------------------------
# T3: reloading lesson 7's tuned networks without ever retraining
# ---------------------------------------------------------------------------------------------------------------------
def checkpoint_stamps(folder: str, years, seeds) -> dict:
    """Modification times of lesson 7's saved tuned networks: unchanged after reloading = reused, not fine-tuned again."""
    return {p: os.path.getmtime(p) for p in (f"{folder}/tuned/tuned_{y}_seed{s}.pt" for y in years for s in seeds)}


def require_checkpoints(folder: str, years, seeds, epochs: dict) -> None:
    """Stop (rather than retrain for hours) if any of lesson 7's saved wide or tuned networks is missing."""
    need = [f"{folder}/wide/fixed_{y}_e{epochs[y]}_seed{s}.pt" for y in years for s in seeds]
    need += [f"{folder}/tuned/tuned_{y}_seed{s}.pt" for y in years for s in seeds]
    missing = [p for p in need if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"{len(missing)} of lesson 7's saved networks are missing (first: {missing[0]}); refusing to "
                           "retrain, since a retrained model would not be the one lesson 7 reported.")
