"""Lesson 4c: one network that reads the chart and the checklist together.

The lesson 4 GRU reads each stock's last 60 daily bars. Some of the strongest known signals reach further
back than 60 bars (12-month momentum, the 52-week high, the 200-day average), and the ten canonical
features summarise exactly those. The hybrid joins the GRU's final 32-number memory with the ten features
and scores all 42 with one output layer ("late fusion"):

    score = w . memory + v . features + b

so its last step is the additive combination, with the weights learned jointly rather than fixed at 50/50.

This lives in its own module, and its inputs reuse the training code unchanged: the training loop only ever
calls ``model(X[days])``, so ``HybridX[days]`` returns the pair (bars, features). Nothing that lesson 4's
saved models depend on is modified.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from nmg.sequences import SeqData, SeqX
from nmg.tensors import DayData


class HybridX:
    """``HybridX[days]`` -> (bars (B, N, 60, 6), features (B, N, F))."""

    def __init__(self, seq: SeqX, feats: torch.Tensor):
        self.seq, self.feats = seq, feats

    def __getitem__(self, days):
        return self.seq[days], self.feats[days]


@dataclass
class HybridData(SeqData):
    """SeqData whose ``X`` holds the per-stock features; ``torch`` returns a HybridX."""

    def torch(self, device: str):
        if device not in self.torch_cache:
            seq = SeqX(torch.tensor(self.bars, device=device), torch.tensor(self.index, device=device),
                       torch.tensor(self.valid, device=device))
            self.torch_cache[device] = (HybridX(seq, torch.tensor(self.X, device=device)),
                                        torch.tensor(self.Y, device=device), torch.tensor(self.labelled, device=device))
        return self.torch_cache[device]


def hybrid_data(ddseq: SeqData, ddfeat: DayData) -> HybridData:
    """Sequences from ``ddseq`` and features from ``ddfeat`` (same days, slots and target)."""
    assert (ddseq.day == ddfeat.day).all() and (ddseq.slot == ddfeat.slot).all() and np.array_equal(ddseq.Y, ddfeat.Y)
    return HybridData(ddseq.sessions, ddseq.day, ddseq.slot, ddfeat.X, ddseq.Y, ddseq.exists, ddseq.labelled,
                      list(ddfeat.x_cols), bars=ddseq.bars, index=ddseq.index, valid=ddseq.valid)


class HybridGRU(nn.Module):
    """GRU over the bars; its final memory joined with the features; one linear layer scores both."""

    def __init__(self, n_features: int, n_fields: int = 6, hidden: int = 32, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(n_fields, hidden, 1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden + n_features, 1)
        self.hidden = hidden

    def forward(self, x) -> torch.Tensor:
        bars, feats = x
        B, N, L, F = bars.shape
        _, h = self.gru(bars.reshape(B * N, L, F))
        joined = torch.cat([h[-1].reshape(B, N, self.hidden), feats], dim=-1)
        return self.head(self.drop(joined)).squeeze(-1)


class Shuffled:
    """Wraps a HybridX: shuffles the bars or the features across stocks within each day (for the reliance test)."""

    def __init__(self, base: HybridX, valid: np.ndarray, part: str, seed: int = 0):
        self.base, self.valid, self.part = base, valid, part
        self.g = torch.Generator().manual_seed(seed)

    def __getitem__(self, days):
        bars, feats = self.base[days]
        bars, feats = bars.clone(), feats.clone()
        for b, d in enumerate(np.asarray(days.cpu())):
            idx = torch.as_tensor(np.flatnonzero(self.valid[d]), device=bars.device)
            perm = idx[torch.randperm(len(idx), generator=self.g).to(bars.device)]
            if self.part == "bars":
                bars[b, idx] = bars[b, perm]
            else:
                feats[b, idx] = feats[b, perm]
        return bars, feats
