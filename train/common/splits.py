"""Artist-grouped splits: no artist appears on both sides of a boundary."""

from __future__ import annotations

import numpy as np


def split_by_artist(artist: np.ndarray, seed: int = 0, train: float = 0.8,
                    val: float = 0.1):
    rng = np.random.default_rng(seed)
    names = np.unique(artist)
    rng.shuffle(names)
    n = len(names)
    tr = names[: int(train * n)]
    va = names[int(train * n): int((train + val) * n)]
    te = names[int((train + val) * n):]
    mask = lambda names_: np.isin(artist, names_)
    return mask(tr), mask(va), mask(te)
