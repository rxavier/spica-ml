"""Cached AB high-level fetch for sequence MBIDs."""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import time

import httpx
import polars as pl

from .. import config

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
    tk = pl.read_parquet(config.FINAL_DATASET / "tracks.parquet")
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
    conn = connect()
    rows = conn.execute("select mbid,payload from highlevel where payload!=''").fetchall()
    sample = json.loads(rows[0][1])["highlevel"]
    classes = []
    for clf, obj in sample.items():
        for cls in obj.get("all") or {}:
            classes.append((clf, cls))
    cols = [f"hl_{c}_{k}" for c, k in classes]
    out = []
    for mbid, payload in rows:
        hl = json.loads(payload).get("highlevel") or {}
        r = {"mbid": mbid}
        for c, k in classes:
            p = (hl.get(c) or {}).get("all") or {}
            r[f"hl_{c}_{k}"] = p.get(k)
        out.append(r)
    df = pl.DataFrame(out, infer_schema_length=None)
    p = config.AB_DIR / "highlevel_full.parquet"
    df.write_parquet(p)
    print("wrote", p, df.shape, "columns", len(cols))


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
