"""KSDS "Jazz88" (San Diego City College): a dated playlist archive per day.

The station publishes one page per calendar day at a path-based URL, so a
backfill is a date loop rather than a pager:

    /playlist/YYYY/MM/DD/       the day's spins, newest first

Each row is a clock time, an artist, and a track cell that also carries the
album. There are no durations and no programme ids, so `gap_next` is
start-to-start like WXYC and the assembled run window is [0, 600] s. The page is
segmented into hourly blocks, which gives the same cut points as a programme
boundary.

Two markup generations are in use (an older table with `CLASS="Tim Fst"` cells
and the current one); both are matched by class prefix, and both list the day in
reverse order.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import html
import re

import httpx

from data.common import config

from . import ksds_store

BASE = "https://www.jazz88.org"
UA = "spica-transitions/0.1 (local research)"
CONCURRENCY = 6

ROW = re.compile(
    r'<TD\s+CLASS="?Tim[^>]*>\s*([^<]+?)\s*</TD>\s*'
    r'<TD\s+CLASS="?Art[^>]*>(.*?)</TD>\s*'
    r'<TD\s+CLASS="?Trk[^>]*>(.*?)</TD>',
    re.S | re.I,
)
CLOCK = re.compile(r"(\d{1,2}):(\d{2})\s*([AP])M", re.I)
ALBUM = re.compile(r"<SPAN\s+CLASS=Alb>(.*?)</SPAN>", re.S | re.I)
TAG = re.compile(r"<[^>]+>")


def _dates(start: str, end: str):
    d, stop = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while d <= stop:
        yield d
        d += dt.timedelta(days=1)


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(TAG.sub(" ", fragment))).strip()


def _track(cell: str) -> tuple[str, str | None]:
    album = ""
    m = ALBUM.search(cell)
    if m:
        album = re.sub(r"^[\u2014\u2013-]\s*", "", _text(m.group(1))).strip()
        cell = cell[: m.start()]
    title = _text(cell).strip("\u201c\u201d\"'")
    return title, (album or None)


def rows_of(body: str) -> list[dict]:
    """Spins of one day, in broadcast order, with offsets from midnight."""
    parsed = []
    # the page lists the day newest first; reverse it into broadcast order
    for clock, artist, cell in reversed(ROW.findall(body)):
        t = CLOCK.search(clock)
        if not t:
            continue
        hour, minute = int(t.group(1)) % 12, int(t.group(2))
        if t.group(3).upper() == "P":
            hour += 12
        title, album = _track(cell)
        artist = _text(artist)
        if not artist or not title:
            continue
        parsed.append(
            {
                "minutes": hour * 60 + minute,
                "artist": artist,
                "title": title,
                "album": album,
            }
        )
    out, day, prev = [], 0, None
    for r in parsed:
        minutes = r["minutes"]
        if prev is not None and minutes < prev - 720:
            day += 1
        prev = minutes
        out.append(
            {
                "position": len(out),
                "offset": day * 1440 + minutes,
                "artist": r["artist"],
                "title": r["title"],
                "album": r["album"],
            }
        )
    for i, r in enumerate(out):
        nxt = out[i + 1] if i + 1 < len(out) else None
        r["gap_next"] = nxt["offset"] - r["offset"] if nxt else None
    return out


async def _get(client: httpx.AsyncClient, url: str) -> str | None:
    for attempt in range(4):
        try:
            r = await client.get(url)
            if r.status_code == 404:
                return None
            if r.status_code == 429 or r.status_code >= 500:
                await asyncio.sleep(min(30, 2**attempt))
                continue
            r.raise_for_status()
            return r.text
        except Exception:
            if attempt == 3:
                return None
            await asyncio.sleep(min(30, 2**attempt))
    return None


async def _pool(items, fn, concurrency: int):
    it = iter(items)

    async def worker():
        for x in it:
            await fn(x)

    await asyncio.gather(*(worker() for _ in range(concurrency)))


async def fetch(start: str, end: str, concurrency: int = CONCURRENCY, refresh: bool = False):
    conn = ksds_store.connect()
    have = {r[0] for r in conn.execute("select airdate from days")}
    todo = [d.isoformat() for d in _dates(start, end) if refresh or d.isoformat() not in have]
    print(f"days to fetch: {len(todo):,} (cached: {len(have):,})", flush=True)
    failed = [0]
    done = [0]

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:

        async def one(day: str):
            y, m, d = day.split("-")
            body = await _get(client, f"{BASE}/playlist/{y}/{m}/{d}/")
            if body is None:
                failed[0] += 1
            else:
                with conn:
                    conn.execute(
                        "insert or replace into days values (?,?,?)",
                        (day, int(dt.datetime.now().timestamp()), body),
                    )
            done[0] += 1
            if done[0] % 200 == 0:
                print(f"  {done[0]:,}/{len(todo):,}", flush=True)

        await _pool(todo, one, concurrency)
    conn.close()
    if failed[0]:
        print(f"WARNING: {failed[0]:,} days failed and were not cached", flush=True)
    print("done", flush=True)


def build() -> None:
    import polars as pl

    conn = ksds_store.connect()
    parts, buf, n = [], [], 0
    for airdate, body in conn.execute("select airdate, body from days order by airdate"):
        for r in rows_of(body):
            buf.append(
                {
                    "station": "ksds",
                    "airdate": airdate,
                    "pid": airdate,
                    "programme": None,
                    "position": r["position"],
                    "offset": r["offset"],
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
            part = config.KSDS_DIR / f"part-{n:04d}.parquet"
            pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
            parts.append(part)
            n += 1
            buf = []
    conn.close()
    if buf:
        part = config.KSDS_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)
    if not parts:
        print("no days cached yet")
        return
    out = config.KSDS_DIR / "plays.parquet"
    pl.scan_parquet([str(p) for p in parts]).sort(
        ["station", "airdate", "pid", "position"]
    ).sink_parquet(out)
    for p in parts:
        p.unlink()
    df = pl.read_parquet(out)
    print(
        f"wrote {out}: {df.height:,} plays over {df['airdate'].n_unique():,} days "
        f"({df['airdate'].min()} .. {df['airdate'].max()})",
        flush=True,
    )

    from data.transitions.sources.resolve import finalize

    finalize(out)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="KSDS Jazz88 playlist archive.")
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--start", default="2009-01-01")
    ap.add_argument("--end", default=dt.date.today().isoformat())
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.start, args.end, args.concurrency, args.refresh))
    else:
        build()


if __name__ == "__main__":
    main()
