"""Packing a daily panel into the shape a network trains on: days x stocks x features.

One trading day is one training example: the whole cross-section at once. Days have
different numbers of stocks, so each day is padded to the same number of slots and two
masks record which slots hold a stock (``exists``) and which also have a label (``labelled``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

from imvf.research.features import BASELINES, FEATURES
from imvf.research.models import cross_sectional_ranks


def gaussian_rank(values: pd.Series, dates: pd.Series) -> pd.Series:
    """Each day, rank the values and map the ranks onto a standard normal (NaN stays NaN)."""
    r = values.groupby(dates).rank()
    n = values.notna().groupby(dates).transform("sum")
    return pd.Series(norm.ppf((r - 0.5) / n), index=values.index)


def add_inputs_and_target(panel: pd.DataFrame, label: str, features=FEATURES) -> list[str]:
    """Add rank inputs (r_*, in (0, 1]), the Gaussian-rank target and the signed baselines (b_*)."""
    ranks = cross_sectional_ranks(panel, list(features))
    x_cols = list(ranks.columns)
    panel[x_cols] = ranks.to_numpy()
    panel["target"] = gaussian_rank(panel[label], panel["date"])
    for name, (col, sign) in BASELINES.items():
        panel[f"b_{name}"] = sign * panel[col]
    panel["b_reversal_1w"] = -panel["rev_1w"]
    panel["b_blend"] = panel[[f"b_{k}" for k in BASELINES]].groupby(panel["date"]).rank(pct=True).mean(axis=1)
    return x_cols


@dataclass
class DayData:
    """The padded arrays plus the mapping back to panel rows."""
    sessions: pd.DatetimeIndex
    day: np.ndarray            # panel row -> day index
    slot: np.ndarray           # panel row -> slot within the day
    X: np.ndarray              # (D, N, F) inputs, rank - 0.5, missing -> 0
    Y: np.ndarray              # (D, N) Gaussian-rank target, 0 where missing
    exists: np.ndarray         # (D, N) a stock occupies the slot
    labelled: np.ndarray       # (D, N) ... and has a label
    x_cols: list[str]
    torch_cache: dict = field(default_factory=dict, repr=False)

    @property
    def D(self) -> int:
        return self.X.shape[0]

    @property
    def nmax(self) -> int:
        return self.X.shape[1]

    @property
    def F(self) -> int:
        return self.X.shape[2]

    def pack(self, values, fill=np.nan) -> np.ndarray:
        """Panel-row values (len = rows) -> (D, N) array."""
        values = np.asarray(values)
        a = np.full((self.D, self.nmax) + values.shape[1:], fill, dtype="float32")
        a[self.day, self.slot] = values
        return a

    def unpack(self, a: np.ndarray) -> np.ndarray:
        """(D, N) array -> panel-row values."""
        return a[self.day, self.slot]

    def fill(self, days, values) -> np.ndarray:
        """A (D, N) array that is NaN except on ``days``."""
        a = np.full((self.D, self.nmax), np.nan, "float32")
        a[days] = values
        return a

    def torch(self, device: str):
        """(X, Y, labelled) as tensors on ``device``, cached."""
        if device not in self.torch_cache:
            self.torch_cache[device] = (torch.tensor(self.X, device=device), torch.tensor(self.Y, device=device),
                                        torch.tensor(self.labelled, device=device))
        return self.torch_cache[device]


def pack_panel(panel: pd.DataFrame, x_cols: list[str], values: np.ndarray | None = None) -> DayData:
    """Pack the panel's inputs (columns ``x_cols``, or a ready rows x features array ``values``) and target."""
    sessions = pd.DatetimeIndex(sorted(panel["date"].unique()))
    day = sessions.get_indexer(panel["date"])
    slot = panel.groupby("date").cumcount().to_numpy()
    D, N, F = len(sessions), int(slot.max()) + 1, len(x_cols)
    X = np.zeros((D, N, F), "float32")
    if values is None:
        X[day, slot] = np.nan_to_num(panel[x_cols].to_numpy() - 0.5, nan=0.0)
    else:
        for j in range(0, F, 16):                                  # a few columns at a time keeps memory low
            X[day, slot, j:j + 16] = np.nan_to_num(values[:, j:j + 16] - 0.5, nan=0.0)
    Y = np.full((D, N), np.nan, "float32")
    Y[day, slot] = panel["target"].to_numpy()
    exists = np.zeros((D, N), bool)
    exists[day, slot] = True
    labelled = exists & ~np.isnan(Y)
    return DayData(sessions, day, slot, X, np.nan_to_num(Y), exists, labelled, x_cols)


def attach_ids(dd: DayData, panel: pd.DataFrame) -> DayData:
    """Record which stock sits in each (day, slot), for portfolio turnover across days."""
    ids = np.full((dd.D, dd.nmax), None, dtype=object)
    ids[dd.day, dd.slot] = panel["stock_id"].to_numpy()
    dd.ids = ids
    return dd
