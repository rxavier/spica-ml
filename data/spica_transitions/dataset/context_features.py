"""Build context groups with mixed random/hard negatives."""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from .. import config

SRC = config.FEATURE_DATASET
OUT = SRC / "context"


def artist_key(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def genre_key(s):
    return (s or "").strip().lower()


def load():
    tk = pl.read_parquet(SRC / "tracks.parquet")
    cols = [c for c in tk.columns if c.startswith("hl_")]
    rcols = [c for c in cols if c.startswith("hl_genre_rosamerica_")]
    rnames = [c.replace("hl_genre_rosamerica_", "") for c in rcols]
    feats = {}
    info = {}
    coarse = {}
    for r in tk.iter_rows(named=True):
        v = [r[c] for c in cols]
        if any(x is None for x in v):
            continue
        if not r.get("artist") or not r.get("title") or r.get("year") is None:
            continue
        feats[r["id"]] = np.asarray(v, np.float32)
        info[r["id"]] = {
            "artist": r["artist"],
            "title": r["title"],
            "year": int(r["year"]),
            "genres": [g for g in (r.get("genres") or []) if g],
        }
        coarse[r["id"]] = rnames[int(np.argmax([r[c] for c in rcols]))]
    return tk, cols, feats, info, coarse


def run(context=6, negatives=15, seed=42, src=None, out=None, chunk=20000):
    global SRC, OUT
    if src:
        SRC = Path(src)
    if out:
        OUT = Path(out)
    tk, cols, feats, info, coarse = load()
    tr = pl.read_parquet(SRC / "transitions.parquet")
    ids = list(feats)
    idx = {x: i for i, x in enumerate(ids)}
    mat = np.stack([feats[x] for x in ids]).astype(np.float32)
    mu = mat.mean(0)
    sd = mat.std(0)
    sd[sd == 0] = 1
    dmat = (mat - mu) / sd
    by = defaultdict(list)
    pools = defaultdict(set)
    track_seqs = defaultdict(set)
    for r in tr.iter_rows(named=True):
        key = (r["source"], r["sequence_id"], r["split"])
        by[key].append(r)
        for tid in (r["prev_id"], r["next_id"]):
            if tid in feats:
                pools[(r["source"], r["split"])].add(tid)
            track_seqs[tid].add((r["source"], r["sequence_id"]))
    artist_groups = defaultdict(list)
    genre_groups = defaultdict(list)
    coarse_groups = defaultdict(list)
    for x in ids:
        artist_groups[artist_key(info[x]["artist"])].append(x)
        coarse_groups[coarse[x]].append(x)
        for g in {genre_key(v) for v in info[x]["genres"]}:
            if g:
                genre_groups[g].append(x)
    rng = random.Random(seed)
    pool_lists = {k: list(v) for k, v in pools.items()}
    pool_sets = {k: set(v) for k, v in pools.items()}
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
        seqkey = (source, seq)
        pool = pool_lists.get((source, split), [])
        pool_set = pool_sets.get((source, split), set())
        if len(pool) < negatives:
            continue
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
            blocked = set(ctx) | {pos}
            negs = []
            neg_types = []
            negset = set()
            artists = {artist_key(info[x]["artist"]) for x in ctx} | {
                artist_key(info[pos]["artist"])
            }
            base_genres = {genre_key(g) for x in ctx for g in info[x]["genres"]} | {
                genre_key(g) for g in info[pos]["genres"]
            }
            base_coarse = {coarse[x] for x in ctx} | {coarse[pos]}

            def valid(x, allow_artist=True):
                if x not in pool_set or x in blocked or x in negset:
                    return False
                if seqkey in track_seqs.get(x, ()):
                    return False
                if not allow_artist and artist_key(info[x]["artist"]) in artists:
                    return False
                return True

            def take(cands, n, typ, allow_artist=True):
                cands = [x for x in dict.fromkeys(cands) if valid(x, allow_artist)]
                if not cands or n <= 0:
                    return
                ci = [idx[x] for x in cands]
                d = ((dmat[ci] - dmat[idx[pos]]) ** 2).sum(1)
                order = np.argsort(-d)
                for j in order[:n]:
                    x = cands[int(j)]
                    if x in negset:
                        continue
                    negs.append(x)
                    negset.add(x)
                    neg_types.append(typ)

            def random_take(n, allow_artist=False):
                attempts = 0
                while len(negs) < negatives and n > 0 and attempts < 1000:
                    x = rng.choice(pool)
                    attempts += 1
                    if valid(x, allow_artist):
                        negs.append(x)
                        negset.add(x)
                        neg_types.append("random")
                        n -= 1

            random_take(5, False)
            art_cands = []
            for a in artists:
                art_cands.extend(artist_groups.get(a, []))
            if len(art_cands) > 64:
                art_cands = rng.sample(art_cands, 64)
            take(art_cands, 4, "same_artist", True)
            if base_genres:
                far = [c for c in coarse_groups if c not in base_coarse]
                rng.shuffle(far)
                leap = []
                for c in far[:6]:
                    g = coarse_groups[c]
                    for x in rng.sample(g, min(32, len(g))):
                        if x not in pool_set:
                            continue
                        leap.append(x)
                        if len(leap) >= 64:
                            break
                take(leap, 3, "genre_leap", True)
                sg = []
                for g in base_genres:
                    sg.extend(
                        rng.sample(genre_groups.get(g, []), min(32, len(genre_groups.get(g, []))))
                        if genre_groups.get(g)
                        else []
                    )
                take(sg, 3, "same_genre", True)
            random_take(negatives - len(negs), False)
            if len(negs) < negatives:
                random_take(negatives - len(negs), True)
            if len(negs) < negatives:
                continue
            buffers[split].append(
                {
                    "source": source,
                    "sequence_id": seq,
                    "split": split,
                    "ctx": [feats[x] for x in ctx],
                    "pos": feats[pos],
                    "negs": [feats[x] for x in negs],
                    "ctx_ids": ctx,
                    "pos_id": pos,
                    "neg_ids": negs,
                    "ctx_len": len(ctx),
                    "ctx_artist": [info[x]["artist"] for x in ctx],
                    "ctx_title": [info[x]["title"] for x in ctx],
                    "ctx_year": [info[x]["year"] for x in ctx],
                    "ctx_genres": [info[x]["genres"] for x in ctx],
                    "pos_artist": info[pos]["artist"],
                    "pos_title": info[pos]["title"],
                    "pos_year": info[pos]["year"],
                    "pos_genres": info[pos]["genres"],
                    "neg_artist": [info[x]["artist"] for x in negs],
                    "neg_title": [info[x]["title"] for x in negs],
                    "neg_year": [info[x]["year"] for x in negs],
                    "neg_genres": [info[x]["genres"] for x in negs],
                    "neg_type": neg_types,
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
        else:
            pl.DataFrame(
                {
                    "source": [],
                    "sequence_id": [],
                    "split": [],
                    "ctx": [],
                    "pos": [],
                    "negs": [],
                    "ctx_ids": [],
                    "pos_id": [],
                    "neg_ids": [],
                    "ctx_len": [],
                }
            ).write_parquet(OUT / f"{split}.parquet")
            print(split, 0, flush=True)
    try:
        outdir.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--context", type=int, default=6)
    p.add_argument("--negatives", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--src")
    p.add_argument("--out")
    p.add_argument("--chunk", type=int, default=20000)
    a = p.parse_args()
    run(a.context, a.negatives, a.seed, a.src, a.out, a.chunk)
