"""Fetch AB low-level features for an arbitrary MBID list into the shared cache.

    python -m data.common.ab.ab_lowlevel_extra --mbids /tmp/lab_uncached.parquet --limit 200000 \
        --concurrency 32

Batches 25 MBIDs per request against the batch endpoint and writes each payload to
``lowlevel_cache.sqlite``, the same cache the corpus build uses, so a rerun skips
what is already there. Random sample with a fixed seed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import time
from pathlib import Path

import httpx
import numpy as np
import polars as pl

from data.common import config

API = "https://acousticbrainz.org/api/v1/low-level"
UA = {"User-Agent": "spica-transitions/0.1 (local research)"}
BATCH = 25


def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(path, timeout=60)
    c.execute("PRAGMA journal_mode=WAL")
    c.execute("CREATE TABLE IF NOT EXISTS lowlevel "
              "(mbid TEXT PRIMARY KEY, payload TEXT, fetched_at INTEGER)")
    c.commit()
    return c


async def fetch(ids, path, concurrency):
    conn = connect(path)
    done = {r[0] for r in conn.execute("select mbid from lowlevel")}
    todo = [m for m in ids if m not in done]
    print(f"wanted {len(ids):,}; cached {len(done):,}; todo {len(todo):,}; "
          f"concurrency {concurrency}", flush=True)
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    ok = missing = failed = 0

    async with httpx.AsyncClient(headers=UA, timeout=90, limits=limits,
                                 follow_redirects=True) as client:
        async def one(batch):
            nonlocal ok, missing, failed
            async with sem:
                data = None
                for attempt in range(7):
                    try:
                        r = await client.get(API, params={"recording_ids": ";".join(batch)})
                        if r.status_code == 429 or r.status_code >= 500:
                            await asyncio.sleep(min(30, 2 ** attempt))
                            continue
                        r.raise_for_status()
                        data = r.json()
                        break
                    except (httpx.HTTPError, ValueError):
                        if attempt == 6:
                            failed += len(batch)
                            return
                        await asyncio.sleep(min(30, 2 ** attempt))
                if data is None:
                    failed += len(batch)
                    return
                now = int(time.time())
                with conn:
                    for mbid in batch:
                        entry = data.get(mbid)
                        if entry:
                            off = min(entry)
                            conn.execute("insert or replace into lowlevel values (?,?,?)",
                                         (mbid, json.dumps(entry[off]), now))
                            ok += 1
                        else:
                            conn.execute("insert or replace into lowlevel values (?,?,?)",
                                         (mbid, "", now))
                            missing += 1
                await asyncio.sleep(0.02)

        tasks = [asyncio.create_task(one(todo[i:i + BATCH]))
                 for i in range(0, len(todo), BATCH)]
        for i, t in enumerate(asyncio.as_completed(tasks), 1):
            await t
            if i % 200 == 0:
                print(f"  batches {i:,}/{len(tasks):,} ok {ok:,} missing {missing:,} "
                      f"failed {failed:,}", flush=True)
    conn.close()
    print(f"done: ok {ok:,} missing {missing:,} failed {failed:,}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbids", required=True, help="parquet with an mbid column")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--cache", default=str(config.AB_DIR / "lowlevel_cache.sqlite"))
    args = ap.parse_args()

    # sorted, so the seeded sample is the same on every run; cached MBIDs are
    # removed before the limit so a rerun makes progress instead of re-sampling.
    ids = sorted(set(pl.read_parquet(args.mbids).get_column("mbid").to_list()))
    con = connect(args.cache)
    cached = {r[0] for r in con.execute("select mbid from lowlevel")}
    con.close()
    uncached = [m for m in ids if m not in cached]
    rng = np.random.default_rng(args.seed)
    todo = uncached
    if args.limit and args.limit < len(uncached):
        todo = [uncached[i] for i in rng.permutation(len(uncached))[: args.limit]]
    print(f"available {len(ids):,}; cached {len(ids) - len(uncached):,}; "
          f"uncached {len(uncached):,}; fetching {len(todo):,}", flush=True)
    asyncio.run(fetch(todo, args.cache, args.concurrency))


if __name__ == "__main__":
    main()
