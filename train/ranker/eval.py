"""Pooled evaluation: rank each positive against positives drawn from other rows.

Every candidate is a track that really did follow something, so they are equally
plausible in principle. A model that only knows "which tracks look typical" scores
chance here; only the context can separate them.
"""

from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from .data.dataset import PoolData, SplitData


def metrics(ranks: np.ndarray, candidates: int) -> dict:
    """Rank-based scores.

    ``r@1`` alone is hard to read against hundreds of candidates. ``hit@k`` says
    whether the answer is in the top k, ``median_rank`` is readable at a glance
    (random would be about half the candidates), and ``p_better`` is the chance
    the positive outscores a randomly chosen other positive — 0.5 is a coin flip,
    and unlike r@1 it does not depend on how many candidates there are.
    """
    return {
        "n": len(ranks),
        "r@1": float((ranks == 1).mean()),
        "hit@5": float((ranks <= 5).mean()),
        "hit@10": float((ranks <= 10).mean()),
        "hit@25": float((ranks <= 25).mean()),
        "hit@50": float((ranks <= 50).mean()),
        "mrr": float((1.0 / ranks).mean()),
        "ndcg@10": float(np.where(ranks <= 10, 1.0 / np.log2(1.0 + ranks), 0.0).mean()),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(ranks.mean()),
        "p_better": float(((candidates - ranks) / (candidates - 1)).mean()),
    }


def ranks(scores: np.ndarray) -> np.ndarray:
    """1-based rank of the positive (column 0); ties count against the model."""
    return 1 + (scores[:, 1:] > scores[:, :1]).sum(axis=1)


def _ctx_mask(ctx_len: np.ndarray) -> torch.Tensor:
    return torch.arange(config.N_CTX)[None, :] < torch.as_tensor(ctx_len)[:, None]


def _by_source(data: SplitData, rows: np.ndarray) -> dict[int, np.ndarray]:
    """Row indices grouped by source, over the whole evaluation set.

    Candidates must come from the split, not from the current batch: drawing 256
    of them from a batch of 128 means heavy duplication, and the duplicates of the
    true positive are masked out, which inflates every score.
    """
    src = np.asarray(data.source)[rows]
    return {int(c): rows[src == c] for c in np.unique(src)}


class _Positives:
    """The catalogue features of sampled rows' positives."""

    def __init__(self, data: SplitData, picks: np.ndarray, pool: PoolData):
        self.ids = np.asarray(data.pos_pool)[picks]                # [n, keys]
        features = pool.batch(self.ids.reshape(-1))
        n, k = self.ids.shape
        self.artist = features["artist"].reshape(n, k)
        self.year = features["year"].reshape(n, k, -1)
        self.genre = features["genre"].reshape(n, k, -1)
        self.lowlevel = features["lowlevel"].reshape(n, k, -1)
        self.vectors = (features["vectors"].reshape(n, k, -1)
                        if "vectors" in features else None)


def _mbid_of_pool(prep=None) -> np.ndarray:
    """Recording identity per catalogue row, for de-duplicating across sources."""
    path = (prep or config.PREP) / "pool" / "ids.json"
    ids = json.loads(path.read_text())
    return np.array([i.split(":", 1)[1] if ":" in i else i for i in ids])


def pooled_scores(model, data: SplitData, keys: int = 256, batch_size: int = 128,
                  device: str = "cpu", seed: int = 0, limit: int = 0,
                  row_subset: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    # evaluations are normally called mid-training, where the model is in train
    # mode: without this, dropout stays active and every score is depressed
    model.eval()
    pool = PoolData()
    pool_mbid = _mbid_of_pool()
    rng = np.random.default_rng(seed)
    rows = np.arange(len(data)) if row_subset is None else np.asarray(row_subset)
    if limit and limit < len(rows):
        # first-N would be one source, because rows are stored grouped by source
        rows = np.sort(np.random.default_rng(seed).permutation(len(rows))[:limit])
    by_source = _by_source(data, rows)
    loader = DataLoader(torch.utils.data.Subset(data, rows), batch_size=batch_size,
                        shuffle=False, num_workers=0)
    out = []
    for batch in loader:
        n = batch["pos_lowlevel"].shape[0]
        batch_rows = rows[len(out) * batch_size: len(out) * batch_size + n]
        src = np.asarray(data.source)[batch_rows]
        picks = np.stack([
            rng.choice(by_source[int(s)], size=keys, replace=len(by_source[int(s)]) < keys)
            for s in src
        ])
        cand = _Positives(data, picks, pool)

        artist = torch.cat([batch["pos_artist"].unsqueeze(1), cand.artist], dim=1).to(device)
        year = torch.cat([batch["pos_year"].unsqueeze(1), cand.year], dim=1).to(device)
        genre = torch.cat([batch["pos_genre"].unsqueeze(1), cand.genre], dim=1).to(device)
        lowlevel = torch.cat([batch["pos_lowlevel"].unsqueeze(1), cand.lowlevel],
                             dim=1).to(device)
        vectors = None
        if cand.vectors is not None and "pos_vectors" in batch:
            vectors = torch.cat([batch["pos_vectors"].unsqueeze(1), cand.vectors],
                                dim=1).to(device)
        ctx_vectors = batch["ctx_vectors"].to(device) if "ctx_vectors" in batch else None
        mask = _ctx_mask(batch["ctx_len"]).to(device)
        with torch.no_grad():
            ctx, summary = model.encode_context(
                batch["ctx_artist"].to(device),
                batch["ctx_year"].to(device), batch["ctx_genre"].to(device),
                batch["ctx_lowlevel"].to(device), mask,
                ctx_vectors=ctx_vectors,
            )
            delta = None
            if getattr(model, "use_delta", False):
                delta = model.anchor_delta(
                    batch["ctx_lowlevel"].to(device), mask, lowlevel)
            logits = model.score(
                summary, model.encode_tracks(artist, year, genre, lowlevel, vectors),
                ctx, mask, delta=delta,
            )
            # The same recording under another source is the same answer, not a
            # competitor: make it a tie so it cannot count as a miss.
            cand_mbid = pool_mbid[cand.ids]
            pos_mbid = pool_mbid[np.asarray(data.pos_pool)[batch_rows]]
            same = torch.from_numpy(cand_mbid == pos_mbid[:, None]).to(logits.device)
            logits = logits.clone()
            logits[:, 1:].masked_fill_(same, float("-inf"))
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
    n_cand = scores.shape[1]
    out = {"overall": metrics(ranks(scores), n_cand)}
    names = data.meta["pool"]["sources"]
    src = np.asarray(data.source)[rows]
    per_source = {}
    for code, name in enumerate(names):
        keep = src == code
        if keep.any():
            m = metrics(ranks(scores[keep]), n_cand)
            out[f"source:{name}"] = m
            per_source[name] = m

    # Equal weight per source: the pooled number is dominated by whichever source
    # happens to have the most rows, which is not the question a library-agnostic
    # model is asked. Sources with fewer than MIN_MACRO_ROWS are recorded but not
    # averaged, so a 500-row slice cannot move the summary.
    MIN_MACRO_ROWS = 1000
    big = [m for m in per_source.values() if m["n"] >= MIN_MACRO_ROWS]
    if big:
        keys = ("r@1", "hit@10", "mrr", "ndcg@10")
        out["macro"] = {k: float(np.mean([m[k] for m in big])) for k in keys}
        out["macro"]["sources"] = len(big)
    ctx_len = np.asarray(data.ctx_len)[rows]
    for label, keep in (("ctx_len:1", ctx_len == 1), ("ctx_len:2", ctx_len == 2),
                        ("ctx_len:3+", ctx_len >= 3)):
        if keep.any():
            out[label] = metrics(ranks(scores[keep]), n_cand)
    cold = load_mask(data.split, "cold.npy")
    if cold is not None:
        cold = cold[rows]
        if cold.any():
            out["cold_start"] = metrics(ranks(scores[cold]), n_cand)
            out["warm"] = metrics(ranks(scores[~cold]), n_cand)
    disjoint = load_mask(data.split, "track_disjoint.npy")
    if disjoint is not None:
        disjoint = disjoint[rows]
        if disjoint.any():
            out["track_disjoint"] = metrics(ranks(scores[disjoint]), n_cand)
    pop = positive_popularity(data)
    if pop is not None:
        pop = pop[rows]
        edges = np.quantile(pop, [0.25, 0.5, 0.75])
        quartile = np.searchsorted(edges, pop, side="right")
        for q in range(4):
            keep = quartile == q
            if keep.sum() >= 100:
                out[f"plays_q{q + 1}"] = metrics(ranks(scores[keep]), n_cand)
    return out


def source_rows(data: SplitData, sources: list[str] | None) -> np.ndarray | None:
    """Rows belonging to the given sources, or all rows when unspecified."""
    if not sources:
        return None
    names = data.meta["pool"]["sources"]
    codes = [names.index(s) for s in sources]
    return np.flatnonzero(np.isin(np.asarray(data.source), codes))


def pooled_evaluate(model, split: str = "test", keys: int = 256, device: str = "cpu",
                    batch_size: int = 128, name: str = "", limit: int = 0,
                    sources: list[str] | None = None) -> dict:
    data = SplitData(split)
    scores, rows = pooled_scores(model, data, keys=keys, batch_size=batch_size,
                                 device=device, limit=limit,
                                 row_subset=source_rows(data, sources))
    result = stratified(scores, data, rows)
    result["split"] = split
    result["scorer"] = name
    result["candidates"] = keys + 1
    return result
