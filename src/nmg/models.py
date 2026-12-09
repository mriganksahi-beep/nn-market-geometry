"""The networks. One is added per lesson; each later one reuses the earlier pieces.

Lesson 1  MLP: each stock scored on its own features. nn.Linear acts on the last axis, so
          the same network scores every stock on every day of a (days, stocks, features) block.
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
