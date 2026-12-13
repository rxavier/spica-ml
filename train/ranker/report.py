"""Final-report evaluation: how well does it choose inside a shaped candidate group?

Training ranks against 256 unconstrained positives. Deployment offers a handful of
records that are deliberately close together — Spica's groups are all "continue the
flow", or all "change it up". This asks the question that maps to that: given a
group of k records of a particular shape, does the model pick the real next one
better than chance?

Shapes are defined by acoustic similarity to the context, so nothing outside the
prepared arrays is needed:

    close   candidates in the top similarity decile
    mid     between the median and that decile
    far     below the median
    mixed   an even spread across all three

A row is only scored for a shape its own positive belongs to, so each row answers
"among records this much like the context, can it find the right one?". This is a
report, not a training signal: the checkpoint is chosen on the pooled metric.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from . import config
from .data.dataset import PoolData, SplitData, unpack_genre, year_features
from .export import load_model

BANDS = {"close": (0.87, 9.9), "mid": (0.75, 0.87), "far": (-9.9, 0.75)}


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9, None)


def _lowlevel_space(pool: PoolData) -> np.ndarray:
    """The 527 lowlevel dims, standardised with the catalogue statistics."""
    ll = np.asarray(pool.lowlevel, dtype=np.float32)
    return np.clip((ll - pool.ll_mean) / pool.ll_std, -10.0, 10.0)


def _context_means(data: SplitData, rows: np.ndarray) -> np.ndarray:
    ctx = np.asarray(data.ctx_pool)[rows]
    clen = np.asarray(data.ctx_len)[rows]
    m = (np.arange(config.N_CTX)[None, :] < clen[:, None]).astype(np.float32)
    ll = np.asarray(data.lowlevel[np.maximum(ctx, 0)], dtype=np.float32)
    ll = np.clip((ll - data.ll_mean) / data.ll_std, -10.0, 10.0)
    return _unit((ll * m[..., None]).sum(1) / np.clip(m.sum(1, keepdims=True), 1, None))


def _sample_group(rng, pool_rows, pos_pool, pool_vec, mean, band, want):
    """Rows whose positives sit in ``band`` of cosine similarity to this context."""
    picked = []
    for _ in range(4):
        draw = rng.choice(pool_rows, size=min(2048, max(64, 32 * want)), replace=True)
        cos = _unit(pool_vec[pos_pool[draw]]) @ mean
        lo, hi = BANDS[band]
        ok = draw[(cos >= lo) & (cos < hi)]
        for row in ok:
            if row not in picked:
                picked.append(row)
            if len(picked) >= want:
                return np.array(picked[:want])
    return np.array(picked) if picked else np.zeros(0, dtype=np.int64)


def group_scores(
    model, split: str, shape: str, k: int, limit: int = 20000, device: str = "cuda", seed: int = 0
) -> dict:
    data = SplitData(split)
    pool = PoolData()
    rows_all = np.arange(len(data))
    if limit and limit < len(rows_all):
        rows_all = np.sort(np.random.default_rng(seed).permutation(len(rows_all))[:limit])
    rng = np.random.default_rng(seed)

    pos_pool = np.asarray(data.pos_pool)
    pool_vec = _lowlevel_space(pool)
    src = np.asarray(data.source)
    by_source = {int(c): rows_all[src[rows_all] == c] for c in np.unique(src[rows_all])}

    means = _context_means(data, rows_all)
    pos_cos = (_unit(pool_vec[pos_pool[rows_all]]) * means).sum(-1)
    lo, hi = BANDS.get(shape, (-9.9, 9.9))
    eligible = (
        np.flatnonzero((pos_cos >= lo) & (pos_cos < hi))
        if shape in BANDS
        else np.arange(len(rows_all))
    )

    batch = 128
    chunks, cos_chunks = [], []
    for start in range(0, len(eligible), batch):
        idx = eligible[start : start + batch]
        rows = rows_all[idx]
        cand = np.full((len(idx), k - 1), -1, dtype=np.int64)
        if shape == "mixed":
            slots = k - 1
            base, extra = divmod(slots, 3)
            plan = {
                "close": base + (1 if extra > 0 else 0),
                "mid": base + (1 if extra > 1 else 0),
                "far": base,
            }
        else:
            plan = {shape: k - 1}
        for i, (r, p) in enumerate(zip(rows, pos_pool[rows])):
            pool_rows = by_source[int(src[r])]
            got = []
            for band, want in plan.items():
                if want:
                    got.extend(
                        _sample_group(rng, pool_rows, pos_pool, pool_vec, means[idx[i]], band, want)
                    )
            got = [g for g in got if pos_pool[g] != p][: k - 1]
            if len(got) < k - 1:
                got = [-1] * (k - 1)
            cand[i] = got
        keep = (cand >= 0).all(1)
        if not keep.any():
            continue
        rows, cand, idx = rows[keep], cand[keep], idx[keep]
        cand_ids = pos_pool[cand]
        feats = pool.batch(cand_ids.reshape(-1))
        n = len(rows)
        artist = torch.cat(
            [
                torch.from_numpy(np.asarray(data.pos_artist)[rows]).unsqueeze(1),
                feats["artist"].reshape(n, k - 1),
            ],
            dim=1,
        ).to(device)
        year = torch.cat(
            [
                year_features(
                    np.asarray(data.pos_year)[rows], data.year_mean, data.year_std
                ).unsqueeze(1),
                feats["year"].reshape(n, k - 1, -1),
            ],
            dim=1,
        ).to(device)
        genre = torch.cat(
            [
                torch.from_numpy(unpack_genre(np.asarray(data.pos_genre)[rows])).unsqueeze(1),
                feats["genre"].reshape(n, k - 1, -1),
            ],
            dim=1,
        ).to(device)
        lowlevel = torch.cat(
            [
                data.lowlevel_of(np.asarray(data.pos_pool)[rows]).unsqueeze(1),
                feats["lowlevel"].reshape(n, k - 1, -1),
            ],
            dim=1,
        ).to(device)
        mask = (
            torch.arange(config.N_CTX)[None, :]
            < torch.as_tensor(np.asarray(data.ctx_len)[rows])[:, None]
        ).to(device)
        with torch.no_grad():
            ctx, summary = model.encode_context(
                torch.from_numpy(np.asarray(data.ctx_artist)[rows]).to(device),
                year_features(np.asarray(data.ctx_year)[rows], data.year_mean, data.year_std).to(
                    device
                ),
                torch.from_numpy(unpack_genre(np.asarray(data.ctx_genre)[rows])).to(device),
                data.lowlevel_of(np.asarray(data.ctx_pool)[rows]).to(device),
                mask,
            )
            logits = model.score(
                summary, model.encode_tracks(artist, year, genre, lowlevel), ctx, mask
            )
        chunks.append(logits.float().cpu().numpy())
        # Same groups, scored by plain cosine to the context mean.
        cos_scores = np.column_stack(
            [
                (_unit(pool_vec[pos_pool[rows]]) * means[idx]).sum(-1),
                (_unit(pool_vec[cand_ids]) * means[idx][:, None, :]).sum(-1),
            ]
        )
        cos_chunks.append(cos_scores)

    scores = np.concatenate(chunks, axis=0)
    ranks = 1 + (scores[:, 1:] >= scores[:, :1]).sum(1)
    cos_all = np.concatenate(cos_chunks, axis=0)
    cos_ranks = 1 + (cos_all[:, 1:] >= cos_all[:, :1]).sum(1)
    return {
        "shape": shape,
        "k": k,
        "rows": len(ranks),
        "r@1": float((ranks == 1).mean()),
        "hit@3": float((ranks <= 3).mean()),
        "p_better": float(((k - ranks) / (k - 1)).mean()),
        "cos_r@1": float((cos_ranks == 1).mean()),
        "chance": 1.0 / k,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--shapes", nargs="+", default=["close", "mid", "far", "mixed"])
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    model = load_model(args.checkpoint, args.device).to(args.device).eval()
    print(f"k={args.k} candidates, chance={1 / args.k:.3f}, {args.split} split")
    print(f"{'shape':8s} {'rows':>7s} {'r@1':>7s} {'hit@3':>7s} {'p_better':>9s} {'cos r@1':>9s}")
    for shape in args.shapes:
        r = group_scores(model, args.split, shape, args.k, limit=args.limit, device=args.device)
        print(
            f"{r['shape']:8s} {r['rows']:7d} {r['r@1']:7.3f} {r['hit@3']:7.3f} "
            f"{r['p_better']:9.3f} {r['cos_r@1']:9.3f}"
        )


if __name__ == "__main__":
    main()
