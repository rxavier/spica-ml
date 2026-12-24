"""Hearts of Space: syndicated ambient/space music archive (JSON API).

The public API (Basic token from the site's own JS) exposes yearly programme
indexes and per-programme details.  Each programme's `albums[].tracks[]` carry
`startPositionInStream` and `duration`, giving a true silence gap between tracks
(`next_start - (start + duration)`), like BBC/Cadence.  Programme `date` is the
latest airing; the earliest date in `airDates` is treated as the original
airdate.  Only pre-2022 programme years are fetched here.
"""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import polars as pl

from data.common import config

from . import hos_store

BASE = "https://api.hos.com/api/v1"
AUTH = "Basic d2Vic2l0ZTpBdXIwcmEh"
UA = "Mozilla/5.0 (X11; Linux x86_64) research"
CONCURRENCY = 4


async def _get(client: httpx.AsyncClient, url: str, params: dict | None = None):
    for attempt in range(4):
        try:
            r = await client.get(url, params=params)
            if r.status_code == 404:
                return None
            if r.status_code in (403, 429) or r.status_code >= 500:
                await asyncio.sleep(min(30, 2**attempt))
                continue
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == 3:
                return None
            await asyncio.sleep(min(30, 2**attempt))
    return None


def _earliest_date(d: dict) -> str | None:
    dates = [x[:10] for x in (d.get("airDates") or []) if isinstance(x, str) and len(x) >= 10]
    if dates:
        return min(dates)
    date = d.get("date")
    return date[:10] if isinstance(date, str) else None


def tracks_of(d: dict) -> list[dict]:
    out = []
    for album in d.get("albums") or []:
        album_title = album.get("title") or None
        label = (album.get("label") or {}).get("name") or None
        for t in album.get("tracks") or []:
            off = t.get("startPositionInStream")
            if off is None:
                continue
            arts = [a.get("name") for a in (t.get("artists") or []) if a.get("name")]
            if not arts:
                arts = [a.get("name") for a in (album.get("artists") or []) if a.get("name")]
            artist = " & ".join(arts)
            title = (t.get("title") or "").strip()
            if not artist or not title:
                continue
            out.append(
                {
                    "off": int(off),
                    "duration": t.get("duration"),
                    "artist": artist,
                    "title": title,
                    "album": album_title,
                    "label": label,
                }
            )
    out.sort(key=lambda x: x["off"])
    return out


async def fetch(start_year: int, end_year: int, concurrency: int = CONCURRENCY) -> None:
    conn = hos_store.connect()
    have_years = {r[0] for r in conn.execute("select year from years")}
    years = [str(y) for y in range(start_year, end_year + 1)]
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    failed = [0]
    async with httpx.AsyncClient(
        headers={"Authorization": AUTH, "User-Agent": UA},
        timeout=60,
        limits=limits,
    ) as client:
        # 1. yearly indexes
        todo_years = [y for y in years if y not in have_years]
        print(
            f"year indexes to fetch: {len(todo_years):,} (cached {len(have_years):,})", flush=True
        )

        async def one_year(y: str):
            doc = await _get(
                client, f"{BASE}/programs/browse", {"yearFrom": y, "yearTo": y, "size": 100}
            )
            if doc is None:
                failed[0] += 1
                return
            body = json.dumps(doc.get("content") or [])
            with conn:
                conn.execute(
                    "insert or replace into years values (?,?,?)", (y, int(time.time()), body)
                )

        it = iter(todo_years)

        async def year_worker():
            for y in it:
                await one_year(y)

        await asyncio.gather(*(year_worker() for _ in range(concurrency)))

        # 2. collect unique programme ids from cached year indexes
        pending: dict[str, str] = {}
        for y, body in conn.execute("select year, body from years"):
            if y not in years:
                continue
            try:
                items = json.loads(body)
            except Exception:
                continue
            for p in items:
                pid = str(p.get("id"))
                if pid not in pending:
                    pending[pid] = p.get("date") or ""
        have_programs = {r[0] for r in conn.execute("select program_id from programs")}
        todo = [
            (pid, date)
            for pid, date in sorted(pending.items(), key=lambda x: int(x[0]))
            if pid not in have_programs
        ]
        print(
            f"programme details to fetch: {len(todo):,} (known {len(have_programs):,})", flush=True
        )
        done = [0]

        async def one_program(pid: str):
            doc = await _get(client, f"{BASE}/programs/{pid}")
            if doc is None:
                failed[0] += 1
                return
            with conn:
                conn.execute(
                    "insert or replace into programs values (?,?,?,?,?)",
                    (pid, _earliest_date(doc), doc.get("title"), int(time.time()), json.dumps(doc)),
                )
            done[0] += 1
            if done[0] % 100 == 0:
                print(f"  programs {done[0]:,}/{len(todo):,} failed {failed[0]:,}", flush=True)

        it2 = iter(todo)

        async def prog_worker():
            for pid, _ in it2:
                await one_program(pid)

        await asyncio.gather(*(prog_worker() for _ in range(concurrency)))
    conn.close()
    if failed[0]:
        print(f"WARNING: {failed[0]:,} requests failed and were not cached", flush=True)
    print("done", flush=True)


def build(memory_limit: str = "4GB", threads: int = 2, ab_concurrency: int = 8) -> None:
    conn = hos_store.connect()
    out = config.HOS_DIR / "plays.parquet"
    parts, buf, n = [], [], 0

    def flush():
        nonlocal buf, n
        if not buf:
            return
        part = config.HOS_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)
        n += 1
        buf = []

    for pid, airdate, programme, body in conn.execute(
        "select program_id, airdate, programme, body from programs order by airdate, program_id"
    ):
        try:
            d = json.loads(body)
        except Exception:
            continue
        tracks = tracks_of(d)
        for i, t in enumerate(tracks):
            nxt = tracks[i + 1] if i + 1 < len(tracks) else None
            gap = None
            if nxt is not None:
                if t["duration"] is not None:
                    gap = nxt["off"] - (t["off"] + int(t["duration"]))
                else:
                    gap = nxt["off"] - t["off"]
            buf.append(
                {
                    "station": "hos",
                    "airdate": airdate,
                    "pid": pid,
                    "programme": programme,
                    "position": i,
                    "offset": t["off"],
                    "duration": t["duration"],
                    "gap_next": gap,
                    "artist": t["artist"],
                    "title": t["title"],
                    "album": t["album"],
                    "release_year": None,
                    "station_tags": [],
                    "artist_mbid": None,
                    "isrc": None,
                }
            )
        if len(buf) >= 100_000:
            flush()
    conn.close()
    flush()
    if not parts:
        print("no programmes cached yet")
        return
    pl.scan_parquet([str(p) for p in parts]).sink_parquet(out)
    for p in parts:
        p.unlink()
    stats = (
        pl.scan_parquet(out)
        .select(
            pl.len().alias("n"),
            pl.col("pid").n_unique().alias("programs"),
            pl.col("airdate").min().alias("first"),
            pl.col("airdate").max().alias("last"),
        )
        .collect()
    )
    print(
        f"wrote {out}: {stats['n'][0]:,} plays over {stats['programs'][0]:,} programmes, "
        f"{stats['first'][0]} .. {stats['last'][0]}",
        flush=True,
    )

    from data.transitions.sources.resolve import finalize

    finalize(out, memory_limit, threads, ab_concurrency)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Hearts of Space archive.")
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--start-year", type=int, default=1990)
    ap.add_argument("--end-year", type=int, default=2021)
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--memory-limit", default="4GB")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ab-concurrency", type=int, default=8)
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.start_year, args.end_year, args.concurrency))
    else:
        build(args.memory_limit, args.threads, args.ab_concurrency)


if __name__ == "__main__":
    main()
