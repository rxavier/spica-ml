"""Echoes: syndicated ambient/electronic/world music programme archive.

WordPress REST API exposes dated programme posts (2010 onward), each carrying a
tracklist table with start offsets, artist, song and album.  Rows are grouped in
half-hour columns and separated by `break` rows, so each half-hour/break-bounded
region is treated as its own order sequence; `gap_next` is start-to-start inside
a region.  Pre-2010 static archive is not crawled here.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import html
import re
import time

import httpx
import polars as pl

from data.common import config

from . import echoes_store

API = "https://echoes.org/wp-json/wp/v2/posts"
UA = "Mozilla/5.0 (X11; Linux x86_64) research"
CONCURRENCY = 4
FIELDS = "id,date,title,content"


def _months(start: str, end: str):
    d = dt.date.fromisoformat(start)
    stop = dt.date.fromisoformat(end)
    d = d.replace(day=1)
    while d < stop:
        nxt = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        yield d.isoformat()[:7], f"{d.isoformat()}T00:00:00", f"{nxt.isoformat()}T00:00:00"
        d = nxt


def _clean(x: str) -> str:
    return (
        re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).replace("\xa0", " ").strip()
    )


def parse_content(content: str) -> list[dict]:
    """Track rows for one programme post, split into break-bounded regions."""
    raw = []
    break_pending = False
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", content, re.S | re.I):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)
        vals = [_clean(x) for x in tds]
        if len(vals) == 4:
            tm, artist, title, album = vals
            m = re.search(r"(\d+):(\d{2}):(\d{2})", tm)
            if not m:
                continue
            off = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            if artist.lower() in ("break", "start time") or not artist or not title:
                break_pending = True
                continue
            raw.append(
                {
                    "off": off,
                    "artist": artist,
                    "title": title,
                    "album": album or None,
                    "break_before": break_pending,
                }
            )
            break_pending = False
        elif vals:
            if any(v.strip().lower() == "break" for v in vals) or any(
                "half hour" in v.lower() for v in vals
            ):
                break_pending = True
            elif any(v.strip() for v in vals):
                # feature/segment announcement, or section header
                break_pending = True
    out = []
    seg = 0
    for i, r in enumerate(raw):
        if i > 0 and r["break_before"]:
            seg += 1
        nxt = raw[i + 1] if i + 1 < len(raw) else None
        gap = None
        if nxt is not None and not nxt["break_before"] and nxt["off"] >= r["off"]:
            gap = nxt["off"] - r["off"]
        out.append({**r, "seg": seg, "gap_next": gap})
    return out


async def _get(client: httpx.AsyncClient, params: dict):
    for attempt in range(4):
        try:
            r = await client.get(API, params=params)
            if r.status_code == 400 and "rest_post_invalid_page_number" in r.text:
                return [], 0
            if r.status_code == 404:
                return [], 0
            if r.status_code in (403, 429) or r.status_code >= 500:
                await asyncio.sleep(min(30, 2**attempt))
                continue
            r.raise_for_status()
            pages = int(r.headers.get("X-WP-TotalPages", "1"))
            return r.json(), pages
        except Exception:
            if attempt == 3:
                return None
            await asyncio.sleep(min(30, 2**attempt))
    return None


async def fetch(start: str, end: str, concurrency: int = CONCURRENCY) -> None:
    conn = echoes_store.connect()
    done_months = {r[0] for r in conn.execute("select month from months")}
    todo = [x for x in _months(start, end) if x[0] not in done_months]
    print(f"months to fetch: {len(todo):,} (cached {len(done_months):,})", flush=True)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:
        done = [0]
        failed = [0]

        async def one_month(item):
            month, after, before = item
            items = []
            page = 1
            while True:
                res = await _get(
                    client,
                    {
                        "after": after,
                        "before": before,
                        "per_page": 100,
                        "page": page,
                        "_fields": FIELDS,
                    },
                )
                if res is None:
                    failed[0] += 1
                    return
                rows, pages = res
                items.extend(rows)
                if page >= pages or not rows:
                    break
                page += 1
            with conn:
                for x in items:
                    title = _clean(x.get("title", {}).get("rendered", ""))
                    if "echoes program" not in title.lower():
                        continue
                    content = x.get("content", {}).get("rendered", "")
                    if "<table" not in content.lower():
                        continue
                    conn.execute(
                        "insert or replace into posts values (?,?,?,?,?)",
                        (str(x["id"]), x["date"][:10], title, int(time.time()), content),
                    )
                conn.execute(
                    "insert or replace into months values (?,?)", (month, int(time.time()))
                )
            done[0] += 1
            if done[0] % 12 == 0:
                print(f"  months {done[0]:,}/{len(todo):,} failed {failed[0]:,}", flush=True)

        it = iter(todo)

        async def worker():
            for item in it:
                await one_month(item)

        await asyncio.gather(*(worker() for _ in range(concurrency)))
    conn.close()
    if failed[0]:
        print(f"WARNING: {failed[0]:,} months failed and were not cached", flush=True)
    print("done", flush=True)


def build(memory_limit: str = "4GB", threads: int = 2, ab_concurrency: int = 8) -> None:
    conn = echoes_store.connect()
    out = config.ECHOES_DIR / "plays.parquet"
    parts, buf, n = [], [], 0

    def flush():
        nonlocal buf, n
        if not buf:
            return
        part = config.ECHOES_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)
        n += 1
        buf = []

    for post_id, airdate, programme, body in conn.execute(
        "select post_id, airdate, programme, body from posts order by airdate, post_id"
    ):
        rows = parse_content(body)
        for i, r in enumerate(rows):
            buf.append(
                {
                    "station": "echoes",
                    "airdate": airdate,
                    "pid": f"{post_id}#{r['seg']}",
                    "programme": programme,
                    "position": i,
                    "offset": r["off"],
                    "duration": None,
                    "gap_next": r["gap_next"],
                    "artist": r["artist"],
                    "title": r["title"],
                    "album": r["album"],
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
        print("no posts cached yet")
        return
    pl.scan_parquet([str(p) for p in parts]).sink_parquet(out)
    for p in parts:
        p.unlink()
    stats = (
        pl.scan_parquet(out)
        .select(
            pl.len().alias("n"),
            pl.col("pid").n_unique().alias("segments"),
            pl.col("airdate").min().alias("first"),
            pl.col("airdate").max().alias("last"),
        )
        .collect()
    )
    print(
        f"wrote {out}: {stats['n'][0]:,} plays over {stats['segments'][0]:,} segments, "
        f"{stats['first'][0]} .. {stats['last'][0]}",
        flush=True,
    )

    from data.transitions.sources.resolve import finalize

    finalize(out, memory_limit, threads, ab_concurrency)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Echoes programme archive.")
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2022-01-01", help="exclusive")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--memory-limit", default="4GB")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ab-concurrency", type=int, default=8)
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.start, args.end, args.concurrency))
    else:
        build(args.memory_limit, args.threads, args.ab_concurrency)


if __name__ == "__main__":
    main()
