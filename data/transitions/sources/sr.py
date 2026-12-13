"""Sveriges Radio P2: a documented playlist API with a broadcast day per call.

Unlike most European public broadcasters, SR serves its playlists as JSON with a
real start and stop per entry, and it keeps the composer in its own field:

    https://api.sr.se/api/v2/playlists/getplaylistbychannelid
        ?id=163&startdatetime=2015-06-01&format=json&size=500

P2 (id 163) is the culture channel — classical, jazz, world, folk. P1 (132) is
mostly talk and P3 (164) is contemporary pop/rock, so only P2 is wired up.

Two quirks:

* The window a request returns can straddle midnight (a 2018 day came back
  spanning 47 hours), so songs are keyed by their own start time and days are
  derived from it at build time.
* `size=100` truncates a day; 500 returns all of it (~150 songs on a modern day,
  ~10 in 2005).

Composer is a separate field, which is what BBC Radio 3 and ABC Classic lacked,
but the titles are in Swedish, so exact artist+title resolution against the
MusicBrainz index only lands around 15-20% of entries. The stage is kept because
adjacency is real and the repertoire is old; expect a modest yield.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import re
from collections import defaultdict

import httpx

from data.common import config

from . import sr_store

API = "https://api.sr.se/api/v2/playlists/getplaylistbychannelid"
UA = "spica-transitions/0.1 (local research)"
CONCURRENCY = 6
# station code -> channel id
CHANNELS = {"srp2": 163}
SIZE = 500
EPOCH = re.compile(r"/Date\((\d+)\)/")


def _dates(start: str, end: str):
    d, stop = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while d <= stop:
        yield d
        d += dt.timedelta(days=1)


def _ms(value: str | None) -> int | None:
    if not value:
        return None
    m = EPOCH.search(value)
    return int(m.group(1)) // 1000 if m else None


async def _get(client: httpx.AsyncClient, url: str) -> dict | None:
    for attempt in range(4):
        try:
            r = await client.get(url)
            if r.status_code == 404:
                return None
            if r.status_code == 429 or r.status_code >= 500:
                await asyncio.sleep(min(30, 2**attempt))
                continue
            r.raise_for_status()
            return r.json()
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


async def fetch(start: str, end: str, concurrency: int = CONCURRENCY, stations=None):
    channels = CHANNELS if stations is None else {k: CHANNELS[k] for k in stations}
    conn = sr_store.connect()
    have = {(r[0], r[1]) for r in conn.execute("select channel, airdate from days")}
    todo = []
    for code, channel in channels.items():
        for d in _dates(start, end):
            if (code, d.isoformat()) not in have:
                todo.append((code, channel, d))
    print(f"days to fetch: {len(todo):,} (cached: {len(have):,})", flush=True)

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    failed = [0]
    done = [0]
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:

        async def one(item):
            code, channel, day = item
            doc = await _get(
                client,
                f"{API}?id={channel}&startdatetime={day.isoformat()}&format=json&size={SIZE}",
            )
            if doc is None:
                failed[0] += 1
                return
            songs = doc.get("song") or []
            rows = []
            for s in songs:
                start_ts = _ms(s.get("starttimeutc"))
                stop_ts = _ms(s.get("stoptimeutc"))
                title = (s.get("title") or "").strip()
                if start_ts is None or not title:
                    continue
                rows.append(
                    (
                        code,
                        start_ts,
                        title,
                        (s.get("artist") or "").strip() or None,
                        (s.get("composer") or "").strip() or None,
                        stop_ts - start_ts if stop_ts and stop_ts > start_ts else None,
                        int(dt.datetime.now().timestamp()),
                    )
                )
            with conn:
                conn.executemany("insert or replace into songs values (?,?,?,?,?,?,?)", rows)
                conn.execute(
                    "insert or replace into days values (?,?,?)",
                    (code, day.isoformat(), int(dt.datetime.now().timestamp())),
                )
            done[0] += 1
            if done[0] % 250 == 0:
                print(f"  {done[0]:,}/{len(todo):,}", flush=True)

        await _pool(todo, one, concurrency)
    conn.close()
    if failed[0]:
        print(f"WARNING: {failed[0]:,} days failed", flush=True)
    print("done", flush=True)


def build() -> None:
    import polars as pl

    conn = sr_store.connect()
    songs = conn.execute(
        "select channel, starttime, title, artist, composer, duration "
        "from songs order by channel, starttime"
    ).fetchall()
    conn.close()
    if not songs:
        print("no songs cached yet")
        return

    by_day = defaultdict(list)
    for channel, start, title, artist, composer, duration in songs:
        airdate = dt.datetime.fromtimestamp(start, dt.UTC).date().isoformat()
        by_day[(channel, airdate)].append(
            {
                "start": start,
                "title": title,
                "artist": artist,
                "composer": composer,
                "duration": duration,
            }
        )

    rows = []
    for (channel, airdate), items in sorted(by_day.items()):
        day_start = dt.datetime.fromisoformat(airdate).replace(tzinfo=dt.UTC).timestamp()
        for i, r in enumerate(items):
            nxt = items[i + 1] if i + 1 < len(items) else None
            gap = None
            if nxt is not None and r["duration"] is not None:
                gap = nxt["start"] - (r["start"] + r["duration"])
            rows.append(
                {
                    "station": channel,
                    "airdate": airdate,
                    "pid": airdate,
                    "programme": None,
                    "position": i,
                    "offset": int(r["start"] - day_start),
                    "duration": r["duration"],
                    "gap_next": gap,
                    "artist": r["artist"] or "",
                    "title": r["title"],
                    "album": None,
                    "release_year": None,
                    "station_tags": [],
                    "artist_mbid": None,
                    "isrc": None,
                }
            )
    rows = [r for r in rows if r["artist"]]
    out = config.SR_DIR / "plays.parquet"
    df = pl.DataFrame(rows, infer_schema_length=None).sort(
        ["station", "airdate", "pid", "position"]
    )
    df.write_parquet(out)
    print(
        f"wrote {out}: {df.height:,} plays over {df['airdate'].n_unique():,} days "
        f"({df['airdate'].min()} .. {df['airdate'].max()})",
        flush=True,
    )


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Sveriges Radio P2 playlists.")
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--start", default="2005-01-01")
    ap.add_argument("--end", default=dt.date.today().isoformat())
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--stations", default="", help="comma-separated codes, default all")
    args = ap.parse_args()
    if args.step == "fetch":
        stations = tuple(c for c in args.stations.split(",") if c) or None
        asyncio.run(fetch(args.start, args.end, args.concurrency, stations))
    else:
        build()


if __name__ == "__main__":
    main()
