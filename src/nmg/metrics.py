"""The yardstick and the training objective.

daily_ic   Spearman rank correlation across stocks on each day, as in india-ml-vs-factors.
           This is how every model is judged.
ic_loss    Minus the daily Pearson correlation between continuous scores and the
           Gaussian-rank target. Ranking the scores would give Spearman exactly, but a rank
           has no usable gradient (a small change in a weight either changes no rank or
           swaps two), so the scores stay continuous and only the target is ranked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

MIN_NAMES_IC = 50      # a day needs at least this many labelled stocks to enter the IC average
MIN_NAMES_LOSS = 20    # ... and this many to contribute to the training loss


def daily_ic(score: np.ndarray, target: np.ndarray, mask: np.ndarray, sessions: pd.DatetimeIndex,
             days=None, min_names: int = MIN_NAMES_IC) -> pd.Series:
    """Spearman IC per day over the stocks where ``mask`` is true and the score exists.

    score, target, mask: (D, N). Days with fewer than ``min_names`` stocks are NaN.
    """
    days = np.arange(score.shape[0]) if days is None else np.asarray(days)
    out = np.full(len(days), np.nan)
    for j, d in enumerate(days):
        m = mask[d] & ~np.isnan(score[d])
        if m.sum() >= min_names:
            out[j] = np.corrcoef(rankdata(score[d, m]), rankdata(target[d, m]))[0, 1]
    return pd.Series(out, index=sessions[days])


def ic_loss(score: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
            min_names: int = MIN_NAMES_LOSS) -> torch.Tensor:
    """Minus the mean daily Pearson correlation. score, target, mask: (days, stocks)."""
    m = mask.float()
    n = m.sum(1)
    s = (score - (score * m).sum(1, keepdim=True) / n.clamp(min=1)[:, None]) * m
    t = (target - (target * m).sum(1, keepdim=True) / n.clamp(min=1)[:, None]) * m
    corr = (s * t).sum(1) / ((s.pow(2).sum(1) * t.pow(2).sum(1) + 1e-12).sqrt())   # finite gradient even for constant scores
    ok = n >= min_names
    return -(corr[ok]).mean()


def zscore_days(a: np.ndarray, exists: np.ndarray) -> np.ndarray:
    """Standardise each day's scores across the stocks that exist (others NaN)."""
    a = np.where(exists, a, np.nan)
    return (a - np.nanmean(a, 1, keepdims=True)) / (np.nanstd(a, 1, keepdims=True) + 1e-12)
