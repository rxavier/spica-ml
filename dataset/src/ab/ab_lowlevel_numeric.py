"""Materialise the lowlevel cache as lowlevel_numeric.parquet.

The original producer was lost in the restructure; the schema is simply the API
payload flattened with '.' and nesting turned into '_', one column per numeric
descriptor, plus ``mbid``. The existing parquet's column list is used as the target
schema so the output stays byte-compatible with everything downstream.

Streams the cache in chunks and writes parts, then concatenates, so a 12 GB sqlite
never has to be in memory.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import polars as pl

import config

CHUNK = 5000
PARTS = config.AB_DIR / "lowlevel_parts"


def flatten(doc: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in doc.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "_"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = float(value)
    return out


def build() -> None:
    cols = [n for n in pl.scan_parquet(config.LOWLEVEL).collect_schema().names()
            if n != "mbid"]
    con = sqlite3.connect(config.AB_DIR / "lowlevel_cache.sqlite")
    total = con.execute("select count(*) from lowlevel where payload != ''").fetchone()[0]
    print(f"{total:,} cached payloads, {len(cols)} target columns", flush=True)

    PARTS.mkdir(parents=True, exist_ok=True)
    for old in PARTS.glob("*.parquet"):
        old.unlink()

    batch: list[tuple[str, dict]] = []
    written = 0
    part = 0

    def flush() -> None:
        nonlocal batch, part, written
        if not batch:
            return
        frame = pl.DataFrame(
            {"mbid": [m for m, _ in batch]}
            | {c: [f.get(c) for _, f in batch] for c in cols},
            schema_overrides={c: pl.Float32 for c in cols},
        )
        frame.write_parquet(PARTS / f"{part:05d}.parquet")
        written += len(batch)
        part += 1
        batch = []
        if part % 10 == 0:
            print(f"  {written:,}/{total:,}", flush=True)

    for mbid, payload in con.execute(
            "select mbid, payload from lowlevel where payload != '' order by mbid"):
        try:
            batch.append((mbid, flatten(json.loads(payload))))
        except Exception:
            continue
        if len(batch) >= CHUNK:
            flush()
    flush()

    (pl.scan_parquet(PARTS / "*.parquet")
        .sink_parquet(config.LOWLEVEL))
    print(f"wrote {config.LOWLEVEL}: {written:,} rows", flush=True)


if __name__ == "__main__":
    build()
