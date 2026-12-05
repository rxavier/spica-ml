"""Build context groups: up to six prior plays plus the positive next track.

Negatives are deliberately *not* materialised. Mining them is the trainer's job:
in-batch sampling (each context scored against every positive in the batch) costs
nothing and avoids the candidate-only shortcut that hand-built negatives create,
and a listwise trainer can sample what it wants from ``tracks.parquet``.

Earlier revisions shipped 15 negatives per row, drawn uniformly over the distinct
tracks of a source and, for the hard types, chosen as the *farthest* tracks in
standardised AB space. Both decisions skewed the task: positives are
frequency-weighted while negatives were not, and the farthest-in-group negatives
were trivially separable.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from data.common import config

SRC = config.FEATURES
OUT = config.CONTEXT


def artist_key(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def genre_key(s):
    return (s or "").strip().lower()


def load():
    # Only the high-level block is needed here; the catalogue also carries 527
    # lowlevel dims, which are not worth decoding to build contexts.
    cols = [c for c in pl.scan_parquet(SRC / "tracks.parquet").collect_schema().names()
            if c.startswith("hl_")]
    tk = pl.read_parquet(SRC / "tracks.parquet",
                         columns=["id", "artist", "title", "year", "genres"] + cols)
    feats = {}
    info = {}
    for r in tk.iter_rows(named=True):
        v = [r[c] for c in cols]
        if any(x is None for x in v):
            continue
        # a missing year is a metadata gap, not a reason to break the sequence
        if not r.get("artist") or not r.get("title"):
            continue
        feats[r["id"]] = np.asarray(v, np.float32)
        info[r["id"]] = {
            "artist": r["artist"],
            "title": r["title"],
            "year": int(r["year"]) if r.get("year") is not None else None,
            "genres": [g for g in (r.get("genres") or []) if g],
        }
    return tk, cols, feats, info


def run(context=6, seed=42, src=None, out=None, chunk=20000):
    global SRC, OUT
    if src:
        SRC = Path(src)
    if out:
        OUT = Path(out)
    tk, cols, feats, info = load()
    tr = pl.read_parquet(SRC / "transitions.parquet")
    by = defaultdict(list)
    for r in tr.iter_rows(named=True):
        by[(r["source"], r["sequence_id"], r["split"])].append(r)
    outdir = OUT / "parts"
    outdir.mkdir(parents=True, exist_ok=True)
    buffers = defaultdict(list)
    parts = defaultdict(list)
    part_no = defaultdict(int)

    def flush(split):
        rows = buffers[split]
        if not rows:
            return
        p = outdir / f"{split}-{part_no[split]:05d}.parquet"
        part_no[split] += 1
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(p)
        parts[split].append(p)
        buffers[split] = []

    for (source, seq, split), rows in by.items():
        rows.sort(key=lambda x: x["position"])
        tids = [rows[0]["prev_id"]] + [r["next_id"] for r in rows]
        for k in range(1, len(tids)):
            pos = tids[k]
            if pos not in feats or tids[k - 1] not in feats:
                continue
            ctx = []
            for j in range(k - 1, max(-1, k - 1 - context), -1):
                if tids[j] not in feats:
                    break
                ctx.append(tids[j])
            ctx = ctx[::-1]
            if not ctx:
                continue
            buffers[split].append(
                {
                    "source": source,
                    "sequence_id": seq,
                    "split": split,
                    "ctx": [feats[x] for x in ctx],
                    "pos": feats[pos],
                    "ctx_ids": ctx,
                    "pos_id": pos,
                    "ctx_len": len(ctx),
                    "ctx_artist": [info[x]["artist"] for x in ctx],
                    "ctx_title": [info[x]["title"] for x in ctx],
                    "ctx_year": [info[x]["year"] for x in ctx],
                    "ctx_genres": [info[x]["genres"] for x in ctx],
                    "pos_artist": info[pos]["artist"],
                    "pos_title": info[pos]["title"],
                    "pos_year": info[pos]["year"],
                    "pos_genres": info[pos]["genres"],
                }
            )
            if len(buffers[split]) >= chunk:
                flush(split)
    for s in list(buffers):
        flush(s)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "features.json").write_text(json.dumps(cols))
    for split in ("train", "val", "test"):
        ps = parts.get(split, [])
        if ps:
            pl.scan_parquet([str(p) for p in ps]).sink_parquet(OUT / f"{split}.parquet")
            for p in ps:
                p.unlink()
            n = pl.scan_parquet(OUT / f"{split}.parquet").select(pl.len()).collect().item()
            print(split, n, flush=True)
            f = pl.scan_parquet(OUT / f"{split}.parquet").collect()
            print(f.group_by("source").agg(pl.len().alias("n")).sort("source"), flush=True)
    print("context rows written to", OUT, flush=True)


if __name__ == "__main__":
    run()
