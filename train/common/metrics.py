"""Rank-based metrics for binary axes, numpy only."""

from __future__ import annotations

import numpy as np


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    pos, neg = y > 0.5, y <= 0.5
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv = np.unique(s, return_inverse=True)
    for g in np.unique(inv):          # average ranks for ties
        sel = inv == g
        if sel.sum() > 1:
            ranks[sel] = ranks[sel].mean()
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * neg.sum()))


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    if (y > 0.5).sum() == 0:
        return float("nan")
    order = np.argsort(-s)
    y = y[order]
    tp = np.cumsum(y > 0.5)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * (y > 0.5)).sum() / (y > 0.5).sum())
