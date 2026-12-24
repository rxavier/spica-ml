"""WREK 91.1 Atlanta playlist archive from the old-site static mirror.

`old.wrek.org/playlist/` is a frozen HTTrack mirror of the station's daily
playlists.  Each day has a 4-hex filename derived from
``md5("timestamp=<ts>")[:4]`` where ``ts`` advances by 86400 per calendar day.
Pages list the day newest-first with clock time, artist, title, album, format
and label — no durations, so `gap_next` is start-to-start (like WXYC / WMBR).

Only the archive is read (2005–2024); there is no poller.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import html
import re
import time

import httpx

from data.common import config

from . import wrek_store

BASE = "https://old.wrek.org/playlist/"
BASE_DATE = dt.date(2024, 7, 26)
BASE_TS = 1722035807
UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
CONCURRENCY = 4
TAG = re.compile(r"<[^>]+>")
CLOCK = re.compile(r"(\d{1,2}):(\d{2})\s*([AP])M", re.I)


def _dates(start: str, end: str):
    d, stop = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while d <= stop:
        yield d
        d += dt.timedelta(days=1)


def url_for(day: dt.date) -> str:
    ts = BASE_TS + (day - BASE_DATE).days * 86400
    name = hashlib.md5(f"timestamp={ts}".encode()).hexdigest()[:4]
    return f"{BASE}index{name}.html?timestamp={ts}"


def _clean(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(TAG.sub(" ", fragment))).strip()


def rows_of(body: str) -> list[dict]:
    """Rows of one day in broadcast order (oldest first), offsets in seconds."""
    parsed = []
    for tr in re.findall(r"<tr[^>]*>.*?</tr>", body, re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        if len(tds) < 6:
            continue
        vals = [_clean(x) for x in tds]
        t = CLOCK.search(vals[0])
        if not t:
            continue
        hour, minute = int(t.group(1)) % 12, int(t.group(2))
        if t.group(3).upper() == "P":
            hour += 12
        if not vals[2] or not vals[1]:
            continue
        parsed.append(
            {
                "offset": (hour * 60 + minute) * 60,
                "artist": vals[2],
                "title": vals[1],
                "album": vals[3] or None,
                "format": vals[4] or None,
                "label": vals[5] or None,
            }
        )
    # The page is newest-first; reversing yields chronological order.
    parsed.reverse()
    for i, r in enumerate(parsed):
        r["position"] = i
    for i, r in enumerate(parsed):
        r["gap_next"] = parsed[i + 1]["offset"] - r["offset"] if i + 1 < len(parsed) else None
    return parsed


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


async def fetch(
    start: str, end: str, concurrency: int = CONCURRENCY, refresh: bool = False
) -> None:
    conn = wrek_store.connect()
    have = {r[0] for r in conn.execute("select airdate from days")}
    todo = [d for d in _dates(start, end) if refresh or d.isoformat() not in have]
    print(f"days to fetch: {len(todo):,} (cached: {len(have):,})", flush=True)
    failed = [0]
    done = [0]
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:

        async def one(day: dt.date):
            body = await _get(client, url_for(day))
            if body is None:
                failed[0] += 1
            else:
                with conn:
                    conn.execute(
                        "insert or replace into days values (?,?,?)",
                        (day.isoformat(), int(time.time()), body),
                    )
            done[0] += 1
            if done[0] % 200 == 0:
                print(f"  {done[0]:,}/{len(todo):,} failed {failed[0]:,}", flush=True)

        await _pool(todo, one, concurrency)
    conn.close()
    if failed[0]:
        print(f"WARNING: {failed[0]:,} days failed and were not cached", flush=True)
    print("done", flush=True)


def build() -> None:
    import polars as pl

    conn = wrek_store.connect()
    outdir = config.WREK_DIR
    parts, buf, n = [], [], 0
    for airdate, body in conn.execute("select airdate, body from days order by airdate"):
        for r in rows_of(body):
            buf.append(
                {
                    "station": "wrek",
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
                    "format": r["format"],
                    "label": r["label"],
                }
            )
        if len(buf) >= 100_000:
            part = outdir / f"part-{n:04d}.parquet"
            pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
            parts.append(part)
            n += 1
            buf = []
    conn.close()
    if buf:
        part = outdir / f"part-{n:04d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)
    if not parts:
        print("no days cached yet")
        return
    out = outdir / "plays.parquet"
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

    ap = argparse.ArgumentParser(description="WREK old-site playlist archive.")
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default="2024-07-27")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.start, args.end, args.concurrency, args.refresh))
    else:
        build()


if __name__ == "__main__":
    main()
