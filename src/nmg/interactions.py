"""Do the interactions a network learns add predictive power? (lesson 2b)

Interactions are selected year by year using only networks trained before each test year,
measured on inputs from before that year, and then handed to ridge as product terms. If
ridge with them beats ridge without them out of sample, the interactions carry information
about future returns; if not, they describe how networks score stocks and nothing more.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from nmg.metrics import daily_ic
from nmg.probe import Ensemble, ale_2d, stability
from nmg.tensors import DayData
from nmg.train import mean_ic

RULE = dict(min_loo_corr=0.5, min_share_agree=0.75, min_strength=0.15)   # bar recalibrated after the ALE correction


def maps_for_models(models, dd: DayData, rows: np.ndarray, ref_days, device: str, n_features: int):
    """2D ALE maps of every feature pair for each network: {pair: (seeds, ka, kb)}."""
    pairs = list(itertools.combinations(range(n_features), 2))
    out = {p: [] for p in pairs}
    for m in models:
        f = Ensemble([m], dd, ref_days, device)
        for p in pairs:
            out[p].append(ale_2d(f, rows, *p)[0])
    return {p: np.stack(v) for p, v in out.items()}


def recurring(maps_by_year: dict, features, rule=RULE) -> pd.DataFrame:
    """Apply the recurrence-and-size rule to maps from several years: {year: {pair: (seeds, ka, kb)}}."""
    years = sorted(maps_by_year)
    pairs = list(next(iter(maps_by_year.values())).keys())
    rows = []
    for p in pairs:
        s = stability(np.stack([maps_by_year[y][p] for y in years]))
        rows.append({"pair": p, "name": f"{features[p[0]]} × {features[p[1]]}", **s})
    t = pd.DataFrame(rows)
    need = int(np.ceil(rule["min_share_agree"] * len(years)))
    t["recurs"] = (t["loo_corr"] >= rule["min_loo_corr"]) & (t["years_agree"] >= need) & (t["strength"] >= rule["min_strength"])
    return t.sort_values(["recurs", "strength"], ascending=False).reset_index(drop=True)


def with_products(X: np.ndarray, pairs) -> np.ndarray:
    """Inputs plus one product column per pair. Inputs are ranks centred on zero, so a product is
    positive when both features sit on the same side of the median and negative otherwise."""
    if not pairs:
        return X
    return np.concatenate([X] + [(X[..., a] * X[..., b])[..., None] for a, b in pairs], axis=-1)


def ridge_fit_on(Xa: np.ndarray, dd: DayData, train_days, val_days, alphas):
    """Closed-form ridge on arbitrary inputs Xa (D, N, K); alpha chosen by validation IC."""
    m = dd.labelled[train_days]
    Xtr, ytr = Xa[train_days][m].astype("float64"), dd.Y[train_days][m].astype("float64")
    xm, ym = Xtr.mean(0), ytr.mean()
    best = None
    for a in alphas:
        beta = np.linalg.solve((Xtr - xm).T @ (Xtr - xm) + a * np.eye(Xa.shape[-1]), (Xtr - xm).T @ (ytr - ym))
        ic = mean_ic(dd, val_days, Xa[val_days] @ beta)
        if best is None or ic > best[1]:
            best = (beta, ic, a)
    return best[0], best[2]

