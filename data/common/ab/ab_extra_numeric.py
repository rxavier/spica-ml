"""Flatten newly cached AB payloads into a numeric parquet, without a full rebuild.

    python -m data.common.ab.ab_extra_numeric --known /tmp/ll_mbids.parquet \
        --meta prep/meta.json --out /tmp/lowlevel_extra.parquet

Selects every cached MBID that is *not* in the known feature set, flattens it to
the prepared 377 columns, and writes parts. The main lowlevel_numeric rebuild
reads the whole 20+ GB cache; this only touches the incremental rows.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import polars as pl

from data.common import config


def flatten(doc: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in doc.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "_"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = float(value)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--known", required=True, help="parquet of MBIDs with features already")
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="/tmp/opencode/extra_parts")
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text())
    cols = [c[3:] for c in meta["lowlevel"]["columns"]]

    known = set(pl.read_parquet(args.known).get_column("mbid").to_list())
    db = sqlite3.connect(config.AB_DIR / "lowlevel_cache.sqlite", timeout=60)
    db.execute("create temp table known (mbid text primary key)")
    db.executemany("insert or ignore into known values (?)", ((m,) for m in known))
    db.commit()

    parts = Path(args.parts)
    parts.mkdir(parents=True, exist_ok=True)
    for old in parts.glob("*.parquet"):
        old.unlink()

    cur = db.execute("""
        select l.mbid, l.payload from lowlevel l
        left join known k on k.mbid = l.mbid
        where l.payload != '' and k.mbid is null
    """)
    batch, part, written = [], 0, 0

    def flush() -> None:
        nonlocal batch, part, written
        if not batch:
            return
        pl.DataFrame(
            {"mbid": [m for m, _ in batch]}
            | {c: [f.get(c) for _, f in batch] for c in cols},
            schema_overrides={c: pl.Float32 for c in cols},
        ).write_parquet(parts / f"{part:05d}.parquet")
        written += len(batch)
        part += 1
        batch = []
        if part % 10 == 0:
            print(f"  {written:,} rows", flush=True)

    while True:
        rows = cur.fetchmany(5000)
        if not rows:
            break
        for mbid, payload in rows:
            try:
                flat = flatten(json.loads(payload))
            except ValueError:
                continue
            if all(c in flat for c in cols):
                batch.append((mbid, flat))
        if len(batch) >= 5000:
            flush()
    flush()
    db.close()

    files = list(parts.glob("*.parquet"))
    if files:
        pl.scan_parquet(str(parts / "*.parquet")).sink_parquet(args.out)
    else:
        pl.DataFrame({"mbid": []} | {c: [] for c in cols},
                     schema_overrides={"mbid": pl.Utf8, **{c: pl.Float32 for c in cols}}
                     ).write_parquet(args.out)
    n = pl.scan_parquet(args.out).select(pl.len()).collect().item()
    print(f"wrote {args.out}: {n:,} rows, {len(cols)} columns", flush=True)


if __name__ == "__main__":
    main()
