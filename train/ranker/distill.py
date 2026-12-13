"""Distill the ID teacher into the content encoder (stage 1: embedding regression).

The teacher (PPMI + SVD over the full transition graph, ``teacher.py``) knows
the sequential structure of real programming but can only speak in track ids.
This stage asks the question that gates the whole distillation direction: how
much of the teacher's structure is predictable from acoustics alone?

Each catalogue track with a teacher embedding becomes one example: the content
encoder (low-level features + year, no artist/genre) must regress onto the
teacher vector, trained with a cosine loss. The held-out mean cosine is the
gate:

    > 0.4   acoustics carry real co-occurrence structure: proceed to stage 2
            (score distillation + ranking).
    ~ 0     they do not: the residual coherence is semantic, and no amount of
            distillation from ids will transfer it. Report and stop.

Splits are grouped by recording MBID: the catalogue is source-keyed, so the
same recording can be several rows, and a row-level split would leak it.

    python -m train.ranker.distill --epochs 30

Memory: the pool arrays are memmapped; one batch of low-level rows plus the
teacher target matrix is a few hundred MB, so this runs on the 3090.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import config
from .config import GENRE_DIM, ModelConfig
from .data.dataset import PoolData, load_meta, year_features
from .models.encoder import TrackEncoder

TEACHER = Path(config.WORK) / "teacher"
OUT = Path(config.WORK) / "distill"


def load_targets(ids: list[str], nodes_path: Path, emb_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the pool that have a teacher embedding, and their targets.

    Pool ids are ``<source>:<mbid>``; the teacher is keyed by mbid.
    """
    nodes = json.loads(nodes_path.read_text())
    emb = np.load(emb_path)
    index = {m: i for i, m in enumerate(nodes)}
    rows, targets = [], []
    for row, track_id in enumerate(ids):
        mbid = track_id.split(":", 1)[1] if ":" in track_id else track_id
        j = index.get(mbid)
        if j is not None:
            rows.append(row)
            targets.append(emb[j])
    return np.array(rows, dtype=np.int64), np.stack(targets)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    prep = config.PREP
    meta = load_meta(prep)
    pool = PoolData(prep)
    ids = json.loads((prep / "pool" / "ids.json").read_text())
    rows, target = load_targets(ids, TEACHER / "nodes.json", TEACHER / "teacher_emb.npy")
    print(f"catalogue {len(ids):,}; with teacher target {len(rows):,}", flush=True)

    # Group the holdout by recording mbid so a recording appearing under two
    # sources cannot sit on both sides.
    mbids = np.array([ids[r].split(":", 1)[1] for r in rows])
    uniq = np.unique(mbids)
    rng = np.random.default_rng(args.seed)
    held = set(rng.choice(uniq, max(1, int(len(uniq) * args.holdout)), replace=False))
    is_held = np.array([m in held for m in mbids])
    train_rows, held_rows = rows[~is_held], rows[is_held]
    print(
        f"train {len(train_rows):,}; held-out {len(held_rows):,} ({len(held):,} mbids)", flush=True
    )

    vec_cols = (meta.get("vectors") or {}).get("columns") or []
    cfg = ModelConfig(
        d_model=args.d_model,
        use_artist=False,
        use_genre=False,
        use_year=True,
        use_lowlevel=True,
        lowlevel_dim=len(meta["lowlevel"]["columns"]),
        use_vectors=bool(vec_cols),
        vector_dim=len(vec_cols),
    )
    print(f"vector block: {len(vec_cols)} dims", flush=True)
    encoder = TrackEncoder(cfg, 1).to(args.device)
    # The teacher lives in d_teacher dims (128); the encoder emits d_model (256).
    # The projection is part of the distilled artifact, not of the deployment
    # model: at inference only the encoder is kept.
    head = torch.nn.Linear(args.d_model, target.shape[1]).to(args.device)
    opt = torch.optim.AdamW(
        list(encoder.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=0.01
    )

    ll = pool.lowlevel
    ll_mean = np.asarray(meta["lowlevel_mean"], dtype=np.float32)
    ll_std = np.asarray(meta["lowlevel_std"], dtype=np.float32)
    year_t = torch.from_numpy(year_features(pool.year, pool.year_mean, pool.year_std).numpy()).to(
        args.device
    )
    target_t = torch.from_numpy(target.astype(np.float32))

    def batch_features(sel: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Target indices -> features (by their pool row) and teacher targets."""
        pool_rows = rows[sel]
        x = np.clip((np.asarray(ll[pool_rows], dtype=np.float32) - ll_mean) / ll_std, -10, 10)
        vec = (
            torch.from_numpy(np.asarray(pool.vectors[pool_rows], dtype=np.float32)).to(args.device)
            if pool.vectors is not None
            else None
        )
        return (
            torch.from_numpy(x).to(args.device),
            year_t[pool_rows].to(args.device),
            target_t[sel].to(args.device),
            vec,
        )

    rows_to_target = {int(r): j for j, r in enumerate(rows)}
    train_idx = np.array([rows_to_target[r] for r in train_rows])
    held_idx = np.array([rows_to_target[r] for r in held_rows])

    best = -1.0
    for epoch in range(args.epochs):
        encoder.train()
        perm = rng.permutation(len(train_idx))
        total = 0.0
        for lo in range(0, len(perm), args.batch):
            sel = train_idx[perm[lo : lo + args.batch]]
            x, y, t, v = batch_features(sel)
            out = head(
                encoder(
                    torch.zeros(len(sel), dtype=torch.long, device=args.device),
                    y,
                    torch.zeros(len(sel), GENRE_DIM, device=args.device),
                    x,
                    vectors=v,
                )
            )
            loss = (1.0 - torch.nn.functional.cosine_similarity(out, t, dim=-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(sel)
        encoder.eval()
        cos = []
        with torch.no_grad():
            for lo in range(0, len(held_idx), args.batch):
                sel = held_idx[lo : lo + args.batch]
                x, y, t, v = batch_features(sel)
                out = head(
                    encoder(
                        torch.zeros(len(sel), dtype=torch.long, device=args.device),
                        y,
                        torch.zeros(len(sel), GENRE_DIM, device=args.device),
                        x,
                        vectors=v,
                    )
                )
                cos.append(torch.nn.functional.cosine_similarity(out, t, dim=-1).cpu())
        held_cos = float(torch.cat(cos).mean())
        print(
            f"epoch {epoch + 1}: loss {total / len(train_idx):.4f} held-out cosine {held_cos:.4f}",
            flush=True,
        )
        if held_cos > best:
            best = held_cos
            OUT.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "encoder": encoder.state_dict(),
                    "head": head.state_dict(),
                    "cfg": cfg,
                    "held_cos": best,
                },
                OUT / "stage1.pt",
            )
    print(
        f"best held-out cosine {best:.4f} ({'PASS' if best > 0.4 else 'FAIL'} gate 0.4)", flush=True
    )


if __name__ == "__main__":
    main()
