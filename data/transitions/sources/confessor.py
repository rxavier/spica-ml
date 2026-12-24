"""Confessor playlist system: WPFW 89.3 (Pacifica, DC) and WSLR 96.5 (Sarasota).

Both stations publish a server-rendered daily playlist via a simple POST:

    POST https://confessor.<host>/playlist/pl_daylist.php   dte=MM/DD/YYYY

The day page is split into shows (`<div class="showName">`) and each show has
its own table of spins with a minute-resolution wall clock, artist, song title,
album and label.  Show boundaries are explicit, so each show block is its own
sequence (`pid = <airdate>#<block>`).  "Show Start / Talk" rows are talk markers
and break adjacency.  There are no durations, so `gap_next` is start-to-start.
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

from . import confessor_store

HOSTS = {
    "wpfw": "confessor.wpfwfm.org",
    "wslr": "confessor.wslr.org",
}
UA = "Mozilla/5.0 (X11; Linux x86_64) research"
CONCURRENCY = 4
TIME = re.compile(r"(\d{1,2}):(\d{2})\s*([AP])M", re.I)


def _dates(start: str, end: str):
    d, stop = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while d < stop:
        yield d
        d += dt.timedelta(days=1)


def _clean(x: str) -> str:
    return (
        re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).replace("\ufffd", "").strip()
    )


def parse_day(station: str, airdate: str, body: str) -> list[dict]:
    """Rows for one day, split into show blocks in broadcast order."""
    out = []
    for bi, block in enumerate(body.split('<div class="showName">')[1:]):
        head = block.split('<div class="playList">', 1)[0]
        programme = _clean(head) or None
        rest = (
            block.split('<div class="playList">', 1)[1] if '<div class="playList">' in block else ""
        )
        raw = []
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", rest, re.S | re.I):
            tds = [_clean(x) for x in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S | re.I)]
            if len(tds) < 5:
                continue
            tm, artist, title, album, label = tds[:5]
            m = TIME.search(tm)
            if not m:
                continue
            hour = int(m.group(1)) % 12 + (12 if m.group(3).upper() == "P" else 0)
            raw.append(
                {
                    "minute": hour * 60 + int(m.group(2)),
                    "artist": artist,
                    "title": title,
                    "album": album or None,
                    "label": label or None,
                }
            )
        # A day's rows are clock-ordered; roll past midnight, then keep only
        # music rows and break adjacency wherever a talk/blank marker sat.
        rows = []
        prev_min, day_add = None, 0
        for r in raw:
            m = r["minute"] + day_add * 1440
            if prev_min is not None and m < prev_min - 120:
                day_add += 1
                m += 1440
            prev_min = m
            talk = (
                r["artist"].strip().lower() == "show start" and r["title"].strip().lower() == "talk"
            )
            valid = bool(r["artist"]) and bool(r["title"]) and not talk
            if not valid:
                if rows:
                    rows[-1]["_break"] = True
                continue
            r["offset"] = m * 60
            rows.append(r)
        pid = f"{airdate}#{bi}"
        for i, r in enumerate(rows):
            nxt = rows[i + 1] if i + 1 < len(rows) else None
            gap = None
            if nxt is not None and not r.get("_break"):
                gap = nxt["offset"] - r["offset"]
            out.append(
                {
                    "station": station,
                    "airdate": airdate,
                    "pid": pid,
                    "programme": programme,
                    "position": i,
                    "offset": r["offset"],
                    "duration": None,
                    "gap_next": gap,
                    "artist": r["artist"],
                    "title": r["title"],
                    "album": r["album"],
                    "release_year": None,
                    "station_tags": [],
                    "artist_mbid": None,
                    "isrc": None,
                    "label": r["label"],
                }
            )
    return out


async def _get(client: httpx.AsyncClient, station: str, day: dt.date) -> str | None:
    url = f"https://{HOSTS[station]}/playlist/pl_daylist.php"
    data = {"dte": day.strftime("%m/%d/%Y")}
    for attempt in range(4):
        try:
            r = await client.post(url, data=data)
            if r.status_code == 404:
                return None
            if r.status_code in (403, 429) or r.status_code >= 500:
                await asyncio.sleep(min(30, 2**attempt))
                continue
            r.raise_for_status()
            return r.text
        except Exception:
            if attempt == 3:
                return None
            await asyncio.sleep(min(30, 2**attempt))
    return None


async def fetch(
    start: str,
    end: str,
    stations: list[str] | None = None,
    concurrency: int = CONCURRENCY,
    refresh: bool = False,
) -> None:
    stations = [s.lower() for s in (stations or list(HOSTS))]
    conn = confessor_store.connect()
    have = {(r[0], r[1]) for r in conn.execute("select station, airdate from days")}
    todo = [
        (st, d)
        for st in stations
        for d in _dates(start, end)
        if refresh or (st, d.isoformat()) not in have
    ]
    print(f"days to fetch: {len(todo):,} (cached: {len(have):,})", flush=True)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:
        it = iter(todo)
        done = [0]
        failed = [0]

        async def worker():
            for station, day in it:
                body = await _get(client, station, day)
                if body is None:
                    failed[0] += 1
                else:
                    with conn:
                        conn.execute(
                            "insert or replace into days values (?,?,?,?)",
                            (station, day.isoformat(), int(time.time()), body),
                        )
                done[0] += 1
                if done[0] % 250 == 0:
                    print(f"  days {done[0]:,}/{len(todo):,} failed {failed[0]:,}", flush=True)

        await asyncio.gather(*(worker() for _ in range(concurrency)))
    conn.close()
    if failed[0]:
        print(f"WARNING: {failed[0]:,} days failed and were not cached", flush=True)
    print("done", flush=True)


def build(memory_limit: str = "4GB", threads: int = 2, ab_concurrency: int = 8) -> None:
    conn = confessor_store.connect()
    out = config.CONFESSOR_DIR / "plays.parquet"
    parts, buf, n = [], [], 0

    def flush():
        nonlocal buf, n
        if not buf:
            return
        part = config.CONFESSOR_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)
        n += 1
        buf = []

    for station, airdate, body in conn.execute(
        "select station, airdate, body from days order by station, airdate"
    ):
        buf.extend(parse_day(station, airdate, body))
        if len(buf) >= 100_000:
            flush()
    conn.close()
    flush()
    if not parts:
        print("no days cached yet")
        return
    pl.scan_parquet([str(p) for p in parts]).sink_parquet(out)
    for p in parts:
        p.unlink()
    stats = (
        pl.scan_parquet(out)
        .select(
            pl.len().alias("n"),
            pl.col("pid").n_unique().alias("airings"),
            pl.col("airdate").min().alias("first"),
            pl.col("airdate").max().alias("last"),
        )
        .collect()
    )
    print(
        f"wrote {out}: {stats['n'][0]:,} plays over {stats['airings'][0]:,} airings, "
        f"{stats['first'][0]} .. {stats['last'][0]}",
        flush=True,
    )
    print(
        pl.scan_parquet(out)
        .group_by("station")
        .agg(pl.len().alias("plays"), pl.col("pid").n_unique().alias("airings"))
        .sort("station")
        .collect(),
        flush=True,
    )

    from data.transitions.sources.resolve import finalize

    finalize(out, memory_limit, threads, ab_concurrency)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Confessor daily playlists (WPFW / WSLR).")
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--end", default="2022-01-01", help="exclusive")
    ap.add_argument("--stations", nargs="*", default=list(HOSTS))
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--memory-limit", default="4GB")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ab-concurrency", type=int, default=8)
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.start, args.end, args.stations, args.concurrency, args.refresh))
    else:
        build(args.memory_limit, args.threads, args.ab_concurrency)


if __name__ == "__main__":
    main()
