"""Flatten the cached full AB low-level JSON into chunked Parquet."""

from __future__ import annotations

import argparse
import json
import sqlite3

import polars as pl

from data.common import config

DB = config.AB_DIR / "lowlevel_cache.sqlite"
PARTS = config.AB_DIR / "lowlevel_flat"
OUT = config.AB_DIR / "lowlevel_full.parquet"


def flatten(obj, prefix=""):
    out = {}
    for k, v in obj.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "_"))
        elif isinstance(v, list):
            if all(x is None or isinstance(x, (int, float, bool)) for x in v):
                out[key] = [float(x) if x is not None else None for x in v]
            else:
                out[key] = json.dumps(v)
        else:
            out[key] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
    return out


def run(limit=None, chunk=1000):
    PARTS.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    total = c.execute("select count(*) from lowlevel where payload!=''").fetchone()[0]
    if limit:
        total = min(total, limit)
    print("rows", total, "chunk", chunk, flush=True)
    cols = None
    n = 0
    part = 0
    while n < total:
        take = min(chunk, total - n)
        rows = c.execute(
            "select mbid,payload from lowlevel where payload!='' order by mbid limit ? offset ?",
            (take, n),
        ).fetchall()
        out = []
        for mbid, payload in rows:
            d = json.loads(payload)
            r = {"mbid": mbid}
            r.update(flatten(d))
            out.append(r)
        if cols is None:
            cols = []
            for r in out:
                for k in r:
                    if k not in cols:
                        cols.append(k)
        norm = [{k: r.get(k) for k in cols} for r in out]
        f = pl.DataFrame(norm, infer_schema_length=None)
        p = PARTS / f"part-{part:04d}.parquet"
        f.write_parquet(p)
        n += len(rows)
        part += 1
        print(f"  {n:,}/{total:,} -> {p.name} {f.width} cols", flush=True)
    c.close()
    parts = sorted(PARTS.glob("part-*.parquet"))
    if parts:
        print("merging", len(parts), "parts", flush=True)
        pl.scan_parquet([str(p) for p in parts]).sink_parquet(OUT)
        print("wrote", OUT, flush=True)
        print(
            "rows",
            pl.scan_parquet(OUT).select(pl.len()).collect().item(),
            "cols",
            len(pl.scan_parquet(OUT).collect_schema().names()),
            flush=True,
        )
        for p in parts:
            p.unlink()
        print("removed parts", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--chunk", type=int, default=1000)
    a = ap.parse_args()
    run(a.limit, a.chunk)
