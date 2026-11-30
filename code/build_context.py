#!/usr/bin/env python3
"""Derive N-context training groups from transitions.parquet + tracks.parquet.

Each group is: N previous context tracks, one positive next track, and sampled
negatives from the same source and split. Tokenization is left to the consumer.
"""
import argparse
import math
import random
import re
import zlib
from collections import defaultdict
from pathlib import Path

import polars as pl

MOODS = ["mood_aggressive", "mood_happy", "mood_sad", "mood_relaxed",
         "mood_party", "mood_acoustic", "mood_electronic"]
MAJOR = {"B": 1, "F#": 2, "Gb": 2, "Db": 3, "C#": 3, "Ab": 4, "G#": 4, "Eb": 5,
         "D#": 5, "Bb": 6, "A#": 6, "F": 7, "C": 8, "G": 9, "D": 10, "A": 11, "E": 12}
MINOR = {"Ab": 1, "G#": 1, "Eb": 2, "D#": 2, "Bb": 3, "A#": 3, "F": 4, "C": 5,
         "G": 6, "D": 7, "A": 8, "E": 9, "B": 10, "F#": 11, "Gb": 11, "Db": 12, "C#": 12}


def artist_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def camelot(key, scale):
    if not key:
        return None
    return (MAJOR if (scale or "").lower().startswith("maj") else MINOR).get(key)


def vector(row):
    required = ["bpm", "key", "key_scale", "energy", *MOODS, "danceability", "timbre", "instrumental"]
    if any(row.get(c) is None for c in required):
        return None
    c = camelot(row["key"], row["key_scale"])
    if c is None:
        return None
    return [row["bpm"] / 200.0, c / 12.0, math.sin(2 * math.pi * c / 12),
            math.cos(2 * math.pi * c / 12), row["energy"],
            *[row[m] for m in MOODS], row["danceability"], row["timbre"],
            row["instrumental"]]


def check_chain(transitions):
    t = transitions.sort(["source", "sequence_id", "position"])
    c = t.with_columns(
        pl.col("prev_id").shift(-1).over("sequence_id").alias("_np"),
        pl.col("position").shift(-1).over("sequence_id").alias("_npos"))
    bad = c.filter(
        (pl.col("_np").is_not_null() & (pl.col("_np") != pl.col("next_id")))
        | (pl.col("_npos").is_not_null() & (pl.col("_npos") != pl.col("position") + 1)))
    if bad.height:
        raise SystemExit(f"chain violations: {bad.height}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--transitions", default="transitions.parquet")
    p.add_argument("--tracks", default="tracks.parquet")
    p.add_argument("--out", default="context")
    p.add_argument("--context", type=int, default=6)
    p.add_argument("--negatives", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    transitions = pl.read_parquet(args.transitions)
    tracks = pl.read_parquet(args.tracks)
    check_chain(transitions)

    feats, meta = {}, {}
    for row in tracks.iter_rows(named=True):
        v = vector(row)
        if v is not None:
            feats[row["id"]] = v
            meta[row["id"]] = artist_key(row["artist"])
    if len(feats) < 2:
        raise SystemExit("not enough tracks with complete features")

    by_seq = defaultdict(list)
    pools = defaultdict(set)
    for row in transitions.iter_rows(named=True):
        by_seq[(row["source"], row["sequence_id"], row["split"])].append(row)
        for tid in (row["prev_id"], row["next_id"]):
            if tid in feats:
                pools[(row["source"], row["split"])].add(tid)

    rng = random.Random(args.seed)
    groups = defaultdict(list)
    for (source, seq, split), rows in by_seq.items():
        rows = sorted(rows, key=lambda r: r["position"])
        for k in range(len(rows) - args.context + 1):
            window = rows[k:k + args.context]
            if any(r["position"] != window[0]["position"] + j for j, r in enumerate(window)):
                continue
            ctx_ids = [r["prev_id"] for r in window]
            if any(tid not in feats for tid in ctx_ids):
                continue
            pos_id = window[-1]["next_id"]
            if pos_id not in feats:
                continue
            artists = {meta.get(tid, "") for tid in ctx_ids} | {meta.get(pos_id, "")}
            pool = [tid for tid in pools[(source, split)]
                    if tid not in ctx_ids and tid != pos_id and meta.get(tid, "") not in artists]
            if len(pool) < args.negatives:
                continue
            negs = rng.sample(pool, args.negatives)
            groups[split].append({
                "source": source, "sequence_id": seq, "split": split,
                "ctx": [feats[tid] for tid in ctx_ids], "pos": feats[pos_id],
                "negs": [feats[tid] for tid in negs],
                "ctx_ids": ctx_ids, "pos_id": pos_id, "neg_ids": negs,
            })

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        frame = pl.DataFrame(groups[split])
        frame.write_parquet(out / f"{split}.parquet")
        print(f"{split}: {frame.height:,}", flush=True)
        if frame.height:
            print(frame.group_by("source").agg(pl.len().alias("groups")).sort("source"), flush=True)


if __name__ == "__main__":
    main()
