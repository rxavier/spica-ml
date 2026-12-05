"""Cached AB high-level fetch for sequence MBIDs."""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import time

import httpx
import polars as pl

from data.common import config

DB = config.AB_DIR / "highlevel_cache.sqlite"
API = "https://acousticbrainz.org/api/v1/high-level"
UA = {"User-Agent": "spica-transitions/0.1 (local research)"}
BATCH = 25


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, timeout=60)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute(
        "CREATE TABLE IF NOT EXISTS highlevel (mbid TEXT PRIMARY KEY, payload TEXT, fetched_at INTEGER)"
    )
    c.commit()
    return c


def wanted():
    tk = pl.read_parquet(config.DATASET / "tracks.parquet")
    return sorted({m for m in tk["mbid"].to_list() if m})


async def fetch(ids, concurrency=8):
    conn = connect()
    done = {r[0] for r in conn.execute("select mbid from highlevel")}
    todo = [m for m in ids if m not in done]
    print(f"mbids {len(ids):,}; cached {len(done):,}; todo {len(todo):,}", flush=True)
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    ok = missing = failed = 0
    async with httpx.AsyncClient(
        headers=UA, timeout=45, limits=limits, follow_redirects=True
    ) as client:

        async def one(batch):
            nonlocal ok, missing, failed
            async with sem:
                data = None
                for attempt in range(7):
                    try:
                        r = await client.get(API, params={"recording_ids": ";".join(batch)})
                        if r.status_code == 429 or r.status_code >= 500:
                            await asyncio.sleep(min(30, 2**attempt))
                            continue
                        r.raise_for_status()
                        data = r.json()
                        break
                    except Exception:
                        if attempt == 6:
                            failed += len(batch)
                            return
                        await asyncio.sleep(min(30, 2**attempt))
                if data is None:
                    failed += len(batch)
                    return
                now = int(time.time())
                with conn:
                    for mbid in batch:
                        entry = data.get(mbid)
                        if not entry:
                            conn.execute(
                                "INSERT OR REPLACE INTO highlevel(mbid,payload,fetched_at) VALUES (?,?,?)",
                                (mbid, "", now),
                            )
                            missing += 1
                        else:
                            off = sorted(entry)[0]
                            conn.execute(
                                "INSERT OR REPLACE INTO highlevel(mbid,payload,fetched_at) VALUES (?,?,?)",
                                (mbid, json.dumps(entry[off]), now),
                            )
                            ok += 1
                await asyncio.sleep(0.05)

        tasks = [asyncio.create_task(one(todo[i : i + BATCH])) for i in range(0, len(todo), BATCH)]
        for i, t in enumerate(asyncio.as_completed(tasks), 1):
            await t
            if i % 100 == 0:
                print(
                    f"  batches {i:,}/{len(tasks):,} ok {ok:,} missing {missing:,} failed {failed:,}",
                    flush=True,
                )
    conn.close()
    print("done", ok, missing, failed, flush=True)


def build():
    """Materialise the cached payloads as highlevel_full.parquet, in chunks.

    900k MBIDs x 71 columns does not belong in one Python list: the cache is
    streamed and written as parts, then concatenated.
    """
    conn = connect()
    first = conn.execute("select payload from highlevel where payload!='' limit 1").fetchone()
    sample = json.loads(first[0])["highlevel"]
    classes = []
    for clf, obj in sample.items():
        for cls in obj.get("all") or {}:
            classes.append((clf, cls))
    cols = [f"hl_{c}_{k}" for c, k in classes]

    parts, buf, n = [], [], 0
    for mbid, payload in conn.execute("select mbid, payload from highlevel where payload!=''"):
        hl = json.loads(payload).get("highlevel") or {}
        r = {"mbid": mbid}
        for c, k in classes:
            r[f"hl_{c}_{k}"] = ((hl.get(c) or {}).get("all") or {}).get(k)
        buf.append(r)
        if len(buf) >= 100_000:
            part = config.AB_DIR / f"hl-part-{n:03d}.parquet"
            pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
            parts.append(part)
            n += 1
            buf = []
    conn.close()
    if buf:
        part = config.AB_DIR / f"hl-part-{n:03d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)

    p = config.AB_DIR / "highlevel_full.parquet"
    (pl.scan_parquet([str(x) for x in parts]).sink_parquet(p))
    for x in parts:
        x.unlink()
    print("wrote", p, pl.scan_parquet(p).select(pl.len()).collect().item(), "rows,",
          len(cols), "columns")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fetch", "build"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "fetch":
        ids = wanted()
        ids = ids[: a.limit] if a.limit else ids
        asyncio.run(fetch(ids, a.concurrency))
    else:
        build()


if __name__ == "__main__":
    main()
