"""The networks. One is added per lesson; each later one reuses the earlier pieces.

Lesson 1  MLP: each stock scored on its own features. nn.Linear acts on the last axis, so
          the same network scores every stock on every day of a (days, stocks, features) block.
Lesson 4  SeqGRU: each stock scored from its last 60 daily bars, read in order by a recurrent layer.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """features -> hidden -> hidden -> 1 score, ReLU and dropout between layers."""

    def __init__(self, n_features: int, hidden: int = 32, dropout: float = 0.2):
        super().__init__()
        self.layer1 = nn.Linear(n_features, hidden)
        self.layer2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, 1)
        self.act, self.drop = nn.ReLU(), nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_hidden: bool = False):
        h1 = self.act(self.layer1(x))                   # first layer: learned "detectors"
        h2 = self.act(self.layer2(self.drop(h1)))       # second layer: combinations of detectors
        score = self.head(self.drop(h2)).squeeze(-1)
        return (score, h1) if return_hidden else score


class SeqGRU(nn.Module):
    """(days, stocks, 60, fields) -> one score per stock: a GRU reads the bars oldest first; its final state is scored.

    A GRU keeps a running summary (the hidden state) and at each day decides, through learned gates,
    how much of the summary to keep and how much to overwrite with what the new bar shows. The same
    weights read every stock, so it learns patterns of price paths, not facts about particular stocks.
    """

    def __init__(self, n_fields: int = 6, hidden: int = 32, layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(n_fields, hidden, layers, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, L, F = x.shape
        out, _ = self.gru(x.reshape(B * N, L, F))
        return self.head(self.drop(out[:, -1])).reshape(B, N)
