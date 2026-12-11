"""Raw daily history as network input: the last 60 bars of every stock, Alpha360-style.

Qlib's Alpha360 gives a model each stock's last 60 days of close, open, high, low, VWAP and volume,
each divided by today's close (volume by today's volume), and lets the model learn its own features.
Here the ratios are taken in logs, then standardised across the day's stocks for each (day back,
field) and clipped at ±3, so every input is a cross-sectional comparison, like the ranked features.

Storing 60 x 6 numbers for every stock-day would take gigabytes, so the bars are stored once per
stock (one flat array) and each day's windows are gathered on the fly from an index:
``index[day, slot, k]`` is the row of the bar k - 59 trading days before that day's bar.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from nmg.library import adjusted_bars
from nmg.tensors import DayData

LOOKBACK = 60
FIELDS = ["close", "open", "high", "low", "vwap", "volume"]
CLIP = 3.0


class SeqX:
    """Indexable like the (days, stocks, features) input tensor: ``SeqX[days]`` -> (B, N, 60, 6)."""

    def __init__(self, bars: torch.Tensor, index: torch.Tensor, valid: torch.Tensor):
        self.bars, self.index, self.valid = bars, index, valid

    def __getitem__(self, days) -> torch.Tensor:
        g = self.bars[self.index[days].long()]                       # (B, N, L, 6) logs
        x = g - g[:, :, -1:, :].clone()                              # relative to today's close / volume
        x[..., 1:5] = g[..., 1:5] - g[:, :, -1:, 0:1]                # open, high, low, vwap: relative to today's close
        m = self.valid[days][:, :, None, None].float()
        n = m.sum(1, keepdim=True).clamp(min=1)
        mu = (x * m).sum(1, keepdim=True) / n
        sd = (((x - mu) * m) ** 2).sum(1, keepdim=True).div(n).sqrt()
        z = ((x - mu) / (sd + 1e-8)).clamp(-CLIP, CLIP)
        return z * m


@dataclass
class SeqData(DayData):
    """DayData whose input is the 60-day bar sequence, gathered on demand (``torch`` returns a SeqX)."""
    bars: np.ndarray = None       # (R, 6) float32 logs of adjusted close, open, high, low, vwap, volume+1
    index: np.ndarray = None      # (D, N, L) int32 rows into ``bars``
    valid: np.ndarray = None      # (D, N) the stock has a full 60-bar history

    def torch(self, device: str):
        if device not in self.torch_cache:
            self.torch_cache[device] = (SeqX(torch.tensor(self.bars, device=device), torch.tensor(self.index, device=device),
                                             torch.tensor(self.valid, device=device)),
                                        torch.tensor(self.Y, device=device), torch.tensor(self.labelled, device=device))
        return self.torch_cache[device]


def build_sequences(prices: pd.DataFrame, dd: DayData, panel: pd.DataFrame, lookback: int = LOOKBACK) -> SeqData:
    """Sequence inputs on the same days and slots as ``dd`` (packed from ``panel``)."""
    b = adjusted_bars(prices[prices["stock_id"].isin(set(panel["stock_id"]))])
    bars = np.log(b[["c", "o", "h", "l", "vwap"]].to_numpy("float64"))
    bars = np.column_stack([bars, np.log1p(b["v"].fillna(0).to_numpy("float64"))]).astype("float32")
    row = pd.Series(np.arange(len(b)), index=pd.MultiIndex.from_frame(b[["stock_id", "date"]]))
    first = b.groupby("stock_id").cumcount().to_numpy()              # bars of history before each row
    pos = row.reindex(pd.MultiIndex.from_frame(panel[["stock_id", "date"]])).to_numpy()
    assert not np.isnan(pos.astype(float)).any(), "a panel row has no bar"
    pos = pos.astype(np.int64)
    ok = first[pos] >= lookback - 1
    idx = np.zeros((dd.D, dd.nmax, lookback), np.int32)
    idx[dd.day, dd.slot] = (pos[:, None] - np.arange(lookback - 1, -1, -1)[None, :]).clip(min=0)
    valid = np.zeros((dd.D, dd.nmax), bool)
    valid[dd.day, dd.slot] = ok
    assert np.isfinite(bars).all(), "non-finite bar"
    return SeqData(dd.sessions, dd.day, dd.slot, np.zeros((dd.D, dd.nmax, 0), "float32"), dd.Y, dd.exists, dd.labelled,
                   [f"{f}_{k}" for k in range(lookback) for f in FIELDS], bars=bars, index=idx, valid=valid)
