"""Materialise the AB low-level *vector* and categorical fields.

``ab_lowlevel_numeric`` keeps only numeric scalars: a 36-dim HPCP, a chord
histogram, an MFCC vector or a key string all fall out of the flattener. This
writes them to their own parquet, keyed by mbid, so experiments can add them as
encoder blocks without touching the byte-compatible 527-column table.

    python -m data.common.ab.lowlevel_vectors --shard 0 --shards 4

Shards split by ``rowid % shards`` so several processes can stream the cache at
once; each writes its own parts, and the final concatenate runs once all
shards are done (``--merge``). Streams in chunks - the cache is never in
memory.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import polars as pl

from data.common import config

# output prefix -> (dotted payload path, expected length)
VECTORS = {
    "hpcp": ("tonal.hpcp.mean", 36),
    "thpcp": ("tonal.thpcp", 36),
    "chords_hist": ("tonal.chords_histogram", 24),
    "mfcc": ("lowlevel.mfcc.mean", 13),
    "gfcc": ("lowlevel.gfcc.mean", 13),
    "barkbands": ("lowlevel.barkbands.mean", 27),
    "erbbands": ("lowlevel.erbbands.mean", 40),
    "melbands": ("lowlevel.melbands.mean", 40),
    "sc_coeffs": ("lowlevel.spectral_contrast_coeffs.mean", 6),
}
STRINGS = {
    "key_key": "tonal.key_key",
    "key_scale": "tonal.key_scale",
    "chords_key": "tonal.chords_key",
    "chords_scale": "tonal.chords_scale",
}

CHUNK = 5000
PARTS = config.AB_DIR / "vector_parts"
OUT = config.AB_DIR / "lowlevel_vectors.parquet"


def columns() -> list[str]:
    out = ["mbid", *STRINGS]
    for prefix, (_, dim) in VECTORS.items():
        out += [f"{prefix}_{i:02d}" for i in range(dim)]
    return out


def schema() -> dict:
    s: dict = {"mbid": pl.Utf8, **{n: pl.Utf8 for n in STRINGS}}
    for prefix, (_, dim) in VECTORS.items():
        s |= {f"{prefix}_{i:02d}": pl.Float32 for i in range(dim)}
    return s


def get(doc: dict, path: str):
    node = doc
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def one(mbid: str, payload: str) -> dict:
    row: dict = {"mbid": mbid}
    try:
        doc = json.loads(payload)
    except ValueError:
        return row
    for name, path in STRINGS.items():
        row[name] = get(doc, path)
    for prefix, (path, dim) in VECTORS.items():
        values = get(doc, path)
        ok = isinstance(values, list) and len(values) == dim
        for i in range(dim):
            row[f"{prefix}_{i:02d}"] = float(values[i]) if ok else None
    return row


def run(shard: int, shards: int) -> None:
    parts = PARTS / f"shard{shard}"
    parts.mkdir(parents=True, exist_ok=True)
    for old in parts.glob("*.parquet"):
        old.unlink()
    con = sqlite3.connect(config.AB_DIR / "lowlevel_cache.sqlite", timeout=60)
    cur = con.execute(
        "select mbid, payload from lowlevel where payload != '' and rowid % ? = ?",
        (shards, shard))
    cols, sch = columns(), schema()
    batch, part, written = [], 0, 0

    def flush() -> None:
        nonlocal batch, part, written
        if not batch:
            return
        pl.DataFrame(batch, schema_overrides=sch).select(cols).write_parquet(
            parts / f"{part:05d}.parquet")
        written += len(batch)
        part += 1
        batch = []
        if part % 10 == 0:
            print(f"  shard {shard}: {written:,} rows", flush=True)

    for mbid, payload in cur:
        batch.append(one(mbid, payload))
        if len(batch) >= CHUNK:
            flush()
    flush()
    con.close()
    print(f"shard {shard} done: {written:,} rows", flush=True)


def merge() -> None:
    files = sorted(PARTS.glob("shard*/*.parquet"))
    if not files:
        raise SystemExit("no parts")
    (pl.scan_parquet([str(f) for f in files])
        .select(columns())
        .sink_parquet(OUT))
    n = pl.scan_parquet(OUT).select(pl.len()).collect().item()
    print(f"wrote {OUT}: {n:,} rows, {len(columns())} columns", flush=True)
    for name in columns()[1:]:
        if name.startswith(("hpcp_", "mfcc_", "key_key", "chords_hist_")):
            have = pl.scan_parquet(OUT).select(pl.col(name).is_not_null().sum()).collect().item()
            print(f"  {name}: {have:,} defined", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()
    if args.merge:
        merge()
    else:
        run(args.shard, args.shards)


if __name__ == "__main__":
    main()
