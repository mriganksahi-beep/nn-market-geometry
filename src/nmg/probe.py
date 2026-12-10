"""Looking inside a trained network.

learning_curves    training vs validation IC by epoch: where overfitting starts
response_curves    move one feature from bottom to top rank, all others at the median
interaction_map    f(a, b) - f(a, mid) - f(mid, b) + f(mid, mid): the part of the score that
                   depends on a and b jointly. Exactly zero for any additive model (ridge).
neuron_table       for each first-layer neuron: how often it fires, what it responds to,
                   and its own IC against future returns

Scores are expressed in cross-sectional standard deviations of each model's real scores,
so a network and ridge can be compared on one scale.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from nmg.metrics import daily_ic
from nmg.tensors import DayData


def learning_curves(histories: pd.DataFrame, years, seed: int = 0, path: str | None = None):
    ncol = 4
    nrow = int(np.ceil(len(years) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3 * nrow), sharey=True, squeeze=False)
    for ax, year in zip(axes.ravel(), years):
        h = histories[(histories["test_year"] == year) & (histories["seed"] == seed)]
        ax.plot(h["epoch"], h["train_ic"], label="training days")
        ax.plot(h["epoch"], h["val_ic"], label="validation block")
        b = h.loc[h["val_ic"].idxmax()]
        ax.scatter([b["epoch"]], [b["val_ic"]], color="black", zorder=3)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(f"model for {year}")
        ax.set_xlabel("epoch")
    for r in range(nrow):
        axes[r, 0].set_ylabel("mean daily IC")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Learning curves (seed {seed}); the dot is the epoch early stopping kept")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


class Ensemble:
    """Average of networks, each scaled by its cross-sectional spread on ``ref_days``."""

    def __init__(self, models, dd: DayData, ref_days, device: str):
        self.models, self.device = list(models), device
        X, _, _ = dd.torch(device)
        self.spreads = []
        for m in self.models:
            m.eval()
            with torch.no_grad():
                s = m(X[torch.as_tensor(ref_days, device=device)]).cpu().numpy()
            self.spreads.append(float(np.nanstd(np.where(dd.exists[ref_days], s, np.nan))))

    def __call__(self, x) -> np.ndarray:
        xt = torch.tensor(np.asarray(x, "float32"), device=self.device)
        out = 0
        with torch.no_grad():
            for m, s in zip(self.models, self.spreads):
                out = out + m(xt).cpu().numpy() / s
        return out / len(self.models)


class Linear:
    """Ridge as a callable on the same scale."""

    def __init__(self, beta, dd: DayData, ref_days):
        self.beta = np.asarray(beta)
        self.spread = float(np.nanstd(np.where(dd.exists[ref_days], dd.X[ref_days] @ self.beta, np.nan)))

    def __call__(self, x) -> np.ndarray:
        return np.asarray(x) @ self.beta / self.spread


def response_curves(f_net, f_lin, features, path: str | None = None, title: str = ""):
    F = len(features)
    grid = np.linspace(-0.5, 0.5, 21)
    base = np.zeros((1, F), "float32")
    fig, axes = plt.subplots(2, int(np.ceil(F / 2)), figsize=(16, 6), sharey=True)
    for j, ax in enumerate(axes.ravel()):
        if j >= F:
            ax.axis("off")
            continue
        x = np.zeros((len(grid), F), "float32")
        x[:, j] = grid
        ax.plot(grid + 0.5, f_net(x) - f_net(base), label="network")
        ax.plot(grid + 0.5, f_lin(x) - f_lin(base), "--", label="ridge")
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_title(features[j])
        ax.set_xlabel("daily rank")
    for row in axes:
        row[0].set_ylabel("score change (cross-sectional SD)")
    axes[0, 0].legend()
    fig.suptitle(title or "Response to one feature, all others at the median")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def interaction_map(f, features, fa: str, fb: str, steps: int = 11) -> np.ndarray:
    F = len(features)
    ia, ib = features.index(fa), features.index(fb)
    g = np.linspace(-0.5, 0.5, steps)
    A, B = np.meshgrid(g, g, indexing="ij")
    x = np.zeros((steps, steps, F), "float32")
    x[..., ia], x[..., ib] = A, B
    xa = np.zeros((steps, F), "float32"); xa[:, ia] = g
    xb = np.zeros((steps, F), "float32"); xb[:, ib] = g
    return f(x) - f(xa)[:, None] - f(xb)[None, :] + f(np.zeros((1, F), "float32"))[0]


def interaction_maps(f, features, pairs, path: str | None = None):
    fig, axes = plt.subplots(1, len(pairs), figsize=(5 * len(pairs), 4.4), squeeze=False)
    out = {}
    for ax, (fa, fb) in zip(axes[0], pairs):
        im = interaction_map(f, features, fa, fb)
        out[(fa, fb)] = im
        lim = max(np.abs(im).max(), 1e-6)
        c = ax.imshow(im.T, origin="lower", extent=[0, 1, 0, 1], cmap="RdBu", vmin=-lim, vmax=lim)
        ax.set_xlabel(f"{fa} (daily rank)")
        ax.set_ylabel(f"{fb} (daily rank)")
        ax.set_title(f"{fa} × {fb}: max |interaction| {lim:.2f} SD")
        fig.colorbar(c, ax=ax, fraction=0.046)
    fig.suptitle("Pure interaction learned by the network (blue = score raised, red = lowered)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig, out


def neuron_table(model, dd: DayData, days, features, device: str, path: str | None = None):
    X, _, _ = dd.torch(device)
    model.eval()
    with torch.no_grad():
        _, h1 = model(X[torch.as_tensor(days, device=device)], return_hidden=True)
    h1 = h1.cpu().numpy()
    ex = dd.exists[days]
    acts, inputs = h1[ex], dd.X[days][ex]
    K, F = acts.shape[1], len(features)
    live = acts.std(0) > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.array([[np.corrcoef(acts[:, k], inputs[:, j])[0, 1] if live[k] else np.nan for j in range(F)]
                         for k in range(K)])
    nic = np.array([np.nanmean(daily_ic(dd.fill(days, h1[..., k]), dd.Y, dd.labelled, dd.sessions, days=days))
                    if live[k] else np.nan for k in range(K)])
    top = [int(np.nanargmax(np.abs(c))) if np.isfinite(c).any() else None for c in corr]
    table = pd.DataFrame({"active_share": (acts > 0).mean(0), "neuron_ic": nic,
                          "responds_most_to": [features[t] if t is not None else "dead" for t in top],
                          "corr_with_it": [corr[k, t] if t is not None else np.nan for k, t in enumerate(top)]})
    order = np.argsort(-np.nan_to_num(np.abs(nic)))
    fig, ax = plt.subplots(figsize=(10, 7))
    c = ax.imshow(np.nan_to_num(corr[order]), cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(F)); ax.set_xticklabels(features, rotation=45, ha="right")
    ax.set_yticks(range(K)); ax.set_yticklabels([f"n{k} (IC {nic[k]:+.3f})" for k in order], fontsize=7)
    ax.set_title("First-layer neurons (rows, sorted by their own IC) vs input features")
    fig.colorbar(c, ax=ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return table, fig


# ---------------------------------------------------------------------------------------
# Lesson 2: honest probes. The median probe above moves one feature while holding every
# other feature at the median, which describes stocks that may not exist (illiquidity and
# traded value move together). Accumulated local effects (ALE; Apley and Zhu, 2020) only
# move a feature a little, within its own neighbourhood, for stocks that actually exist,
# and add up those local changes.
# ---------------------------------------------------------------------------------------

def _edges(v: np.ndarray, bins: int) -> np.ndarray:
    return np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)))


def _bin(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2)


def ale_1d(f, rows: np.ndarray, j: int, bins: int = 10):
    """First-order ALE of feature j. rows: real input rows (n, F). Returns (edges, effect at edges)."""
    e = _edges(rows[:, j], bins)
    k = _bin(rows[:, j], e)
    lo, hi = rows.copy(), rows.copy()
    lo[:, j], hi[:, j] = e[k], e[k + 1]
    d = f(hi) - f(lo)
    n = np.bincount(k, minlength=len(e) - 1)
    local = np.bincount(k, weights=d, minlength=len(e) - 1) / np.maximum(n, 1)
    acc = np.concatenate([[0.0], np.cumsum(local)])
    acc -= np.average((acc[:-1] + acc[1:]) / 2, weights=n)            # centre on the average stock
    return e, acc


def median_probe(f, F: int, j: int, edges: np.ndarray) -> np.ndarray:
    """Lesson 1's probe evaluated at the same points: feature j moved, all others at the median."""
    x = np.zeros((len(edges), F), "float32")
    x[:, j] = edges
    out = f(x)
    return out - out.mean()


def ale_2d(f, rows: np.ndarray, a: int, b: int, bins: int = 5, min_count: int = 30):
    """Second-order ALE of features a and b (Apley and Zhu, 2020): the pure interaction, measured only
    where stocks exist.

    1. For the stocks in each cell of an a-by-b grid, average the double difference
       f(a_hi, b_hi) - f(a_lo, b_hi) - f(a_hi, b_lo) + f(a_lo, b_lo), and accumulate over the grid.
    2. Remove what is left of each feature's own effect: the accumulated surface's average change along
       a, weighted by how b is distributed within each a-bin, and likewise along b. (Subtracting row and
       column means instead is only correct when a and b are unrelated; with correlated features it leaves
       an order-dependent artefact.)
    3. Centre on the average stock.
    Cells with fewer than ``min_count`` stocks are NaN (shown blank). Returns (map[ka, kb], counts[ka, kb]).
    """
    ea, eb = _edges(rows[:, a], bins), _edges(rows[:, b], bins)
    ka, kb = _bin(rows[:, a], ea), _bin(rows[:, b], eb)
    def at(ai, bi):
        x = rows.copy()
        x[:, a], x[:, b] = ea[ka + ai], eb[kb + bi]
        return f(x)
    d = at(1, 1) - at(0, 1) - at(1, 0) + at(0, 0)
    na, nb = len(ea) - 1, len(eb) - 1
    cell = ka * nb + kb
    n = np.bincount(cell, minlength=na * nb).reshape(na, nb).astype(float)
    local = np.bincount(cell, weights=d, minlength=na * nb).reshape(na, nb) / np.maximum(n, 1)
    g = np.zeros((na + 1, nb + 1))                                   # accumulated surface at grid corners
    g[1:, 1:] = np.cumsum(np.cumsum(local, 0), 1)
    wa = n / np.maximum(n.sum(1, keepdims=True), 1)                  # distribution of b within each a-bin
    wb = n / np.maximum(n.sum(0, keepdims=True), 1)                  # distribution of a within each b-bin
    da = ((g[1:, 1:] - g[:-1, 1:]) + (g[1:, :-1] - g[:-1, :-1])) / 2     # change along a, at each cell's middle in b
    db = ((g[1:, 1:] - g[1:, :-1]) + (g[:-1, 1:] - g[:-1, :-1])) / 2     # change along b, at each cell's middle in a
    ha = np.concatenate([[0.0], np.cumsum((wa * da).sum(1))])
    hb = np.concatenate([[0.0], np.cumsum((wb * db).sum(0))])
    pure = g - ha[:, None] - hb[None, :]
    cellval = (pure[:-1, :-1] + pure[1:, :-1] + pure[:-1, 1:] + pure[1:, 1:]) / 4
    cellval = cellval - (cellval * n).sum() / n.sum()
    return np.where(n >= min_count, cellval, np.nan), n.astype(int)


def stability(maps: np.ndarray) -> dict:
    """Does an interaction recur? maps: (years, seeds, ka, kb) ALE maps of one feature pair.

    Seeds are averaged within each year. For each year, its map is correlated with the average
    of the *other* years (leave one out), over cells populated in every year. Returns the mean of
    those correlations, the number of years agreeing (correlation > 0), and the strength (RMS of
    the all-years map, in cross-sectional SD).
    """
    year_maps = np.nanmean(maps, axis=1)
    ok = np.isfinite(year_maps).all(0)
    if ok.sum() < 4:
        return {"loo_corr": np.nan, "years_agree": 0, "strength": np.nan, "cells": int(ok.sum())}
    v = year_maps[:, ok]
    cors = []
    for y in range(len(v)):
        others = np.delete(v, y, axis=0).mean(0)
        cors.append(np.corrcoef(v[y], others)[0, 1] if v[y].std() > 0 and others.std() > 0 else np.nan)
    cors = np.array(cors)
    return {"loo_corr": float(np.nanmean(cors)), "years_agree": int((cors > 0).sum()),
            "strength": float(np.sqrt((v.mean(0) ** 2).mean())), "cells": int(ok.sum())}
