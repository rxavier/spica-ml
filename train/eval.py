"""Pooled evaluation: rank each positive against positives drawn from other rows.

Every candidate is a track that really did follow something, so they are equally
plausible in principle. A model that only knows "which tracks look typical" scores
chance here; only the context can separate them.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .data.dataset import PoolData, SplitData


def metrics(ranks: np.ndarray) -> dict:
    return {
        "n": len(ranks),
        "r@1": float((ranks == 1).mean()),
        "r@5": float((ranks <= 5).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "ndcg@10": float(np.where(ranks <= 10, 1.0 / np.log2(1.0 + ranks), 0.0).mean()),
    }


def ranks(scores: np.ndarray) -> np.ndarray:
    """1-based rank of the positive (column 0); ties count against the model."""
    return 1 + (scores[:, 1:] >= scores[:, :1]).sum(axis=1)


def _ctx_mask(ctx_len: np.ndarray) -> torch.Tensor:
    return torch.arange(config.N_CTX)[None, :] < torch.as_tensor(ctx_len)[:, None]


def _candidate_rows(data: SplitData, keys: int, rows: np.ndarray, rng) -> np.ndarray:
    """Per source, sample other rows and use their positives as candidates."""
    src = np.asarray(data.source)[rows]
    by_source = {int(c): np.flatnonzero(src == c) for c in np.unique(src)}
    picks = np.empty((len(rows), keys), dtype=np.int64)
    for i, s in enumerate(src):
        pool = by_source[int(s)]
        picks[i] = rng.choice(pool, size=keys, replace=len(pool) < keys)
    return picks


class _Positives:
    """The catalogue features of sampled rows' positives."""

    def __init__(self, data: SplitData, rows: np.ndarray, picks: np.ndarray, pool: PoolData):
        self.ids = np.asarray(data.pos_pool)[rows][picks]          # [n, keys]
        features = pool.batch(self.ids.reshape(-1))
        n, k = self.ids.shape
        self.ab = features["ab"].reshape(n, k, -1)
        self.artist = features["artist"].reshape(n, k)
        self.year = features["year"].reshape(n, k)
        self.genre = features["genre"].reshape(n, k, -1)


def pooled_scores(model, data: SplitData, keys: int = 256, batch_size: int = 128,
                  device: str = "cpu", seed: int = 0, limit: int = 0) -> tuple[np.ndarray, np.ndarray]:
    pool = PoolData()
    rng = np.random.default_rng(seed)
    rows = np.arange(len(data))
    if limit and limit < len(rows):
        # first-N would be one source, because rows are stored grouped by source
        rows = np.sort(np.random.default_rng(seed).permutation(len(rows))[:limit])
    loader = DataLoader(torch.utils.data.Subset(data, rows), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    out = []
    for batch in loader:
        n = batch["pos_ab"].shape[0]
        batch_rows = rows[len(out) * batch_size: len(out) * batch_size + n]
        picks = _candidate_rows(data, keys, batch_rows, rng)
        cand = _Positives(data, batch_rows, picks, pool)

        ab = torch.cat([batch["pos_ab"].unsqueeze(1), cand.ab], dim=1).to(device)
        artist = torch.cat([batch["pos_artist"].unsqueeze(1), cand.artist], dim=1).to(device)
        year = torch.cat([batch["pos_year"].unsqueeze(1), cand.year], dim=1).to(device)
        genre = torch.cat([batch["pos_genre"].unsqueeze(1), cand.genre], dim=1).to(device)
        mask = _ctx_mask(batch["ctx_len"]).to(device)
        with torch.no_grad():
            ctx, summary = model.encode_context(
                batch["ctx_ab"].to(device), batch["ctx_artist"].to(device),
                batch["ctx_year"].to(device), batch["ctx_genre"].to(device), mask,
            )
            logits = model.score_embeddings(ctx, summary, model.encode_tracks(ab, artist, year, genre), mask)
        scores = logits.float().cpu().numpy()
        # A candidate that *is* the row's positive would tie with the truth.
        own = cand.ids == np.asarray(data.pos_pool)[batch_rows][:, None]
        scores[:, 1:] = np.where(own, -np.inf, scores[:, 1:])
        out.append(scores)
    return np.concatenate(out, axis=0), rows


def load_mask(split: str, name: str) -> np.ndarray | None:
    path = config.PREP / "splits" / split / name
    return np.load(path) if path.exists() else None


def positive_popularity(data: SplitData) -> np.ndarray:
    train = config.PREP / "splits" / "train" / "pos_pool.i32.npy"
    if not train.exists():
        return None
    pos = np.asarray(np.load(train, mmap_mode="r"))
    size = int(data.meta["pool"]["rows"])
    counts = np.bincount(pos[pos >= 0], minlength=size)
    return counts[np.maximum(np.asarray(data.pos_pool), 0)]


def stratified(scores, data: SplitData, rows: np.ndarray) -> dict:
    out = {"overall": metrics(ranks(scores))}
    names = data.meta["pool"]["sources"]
    src = np.asarray(data.source)[rows]
    for code, name in enumerate(names):
        keep = src == code
        if keep.any():
            out[f"source:{name}"] = metrics(ranks(scores[keep]))
    ctx_len = np.asarray(data.ctx_len)[rows]
    for label, keep in (("ctx_len:1", ctx_len == 1), ("ctx_len:2", ctx_len == 2),
                        ("ctx_len:3+", ctx_len >= 3)):
        if keep.any():
            out[label] = metrics(ranks(scores[keep]))
    cold = load_mask(data.split, "cold.npy")
    if cold is not None:
        cold = cold[rows]
        if cold.any():
            out["cold_start"] = metrics(ranks(scores[cold]))
            out["warm"] = metrics(ranks(scores[~cold]))
    disjoint = load_mask(data.split, "track_disjoint.npy")
    if disjoint is not None:
        disjoint = disjoint[rows]
        if disjoint.any():
            out["track_disjoint"] = metrics(ranks(scores[disjoint]))
    pop = positive_popularity(data)
    if pop is not None:
        pop = pop[rows]
        edges = np.quantile(pop, [0.25, 0.5, 0.75])
        quartile = np.searchsorted(edges, pop, side="right")
        for q in range(4):
            keep = quartile == q
            if keep.sum() >= 100:
                out[f"plays_q{q + 1}"] = metrics(ranks(scores[keep]))
    return out


def pooled_evaluate(model, split: str = "test", keys: int = 256, device: str = "cpu",
                    batch_size: int = 128, name: str = "", limit: int = 0) -> dict:
    data = SplitData(split)
    scores, rows = pooled_scores(model, data, keys=keys, batch_size=batch_size,
                                 device=device, limit=limit)
    result = stratified(scores, data, rows)
    result["split"] = split
    result["scorer"] = name
    result["candidates"] = keys + 1
    return result
