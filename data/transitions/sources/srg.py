"""SRG SSR: Radio SRF song lists by channel and day.

The Integration Layer answers a date range with an ordered song list per channel,
one call per day, back to 2010:

    /integrationlayer/2.0/srf/songList/radio/byChannel/<id>
        ?from=2015-06-01T00:00:00+02:00&to=2015-06-02T00:00:00+02:00&pageSize=500

Four channels carry music that AcousticBrainz can plausibly resolve — SRF 3 and
Virus (pop/rock/alternative), Musikwelle (folk/schlager/country) and SRF 1
(mixed). Kultur is classical (performer credits, our known failure) and News has
no music, so neither is wired up.

Two normalisations matter downstream: from about 2017 the artist and title are
logged in capitals, and Swiss acts carry a ` (CH)` suffix, which is not part of
the name.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import re

import httpx

from data.common import config

from . import srg_store

API = "https://il.srgssr.ch/integrationlayer/2.0/srf/songList/radio/byChannel"
UA = "spica-transitions/0.1 (local research)"
CONCURRENCY = 8
CHANNELS = {
    "srf3": "dd0fa1ba-4ff6-4e1a-ab74-d7e49057d96f",
    "virus": "66815fe2-9008-4853-80a5-f9caaffdf3a9",
    "musikwelle": "a9c5c070-8899-46c7-ac27-f04f1be902fd",
    "srf1": "69e8ac16-4327-4af4-b873-fd5cd6e895a7",
}
SWISS = re.compile(r"\s*\((?:CH|ch)\)\s*$")


def _dates(start: str, end: str):
    d, stop = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while d <= stop:
        yield d
        d += dt.timedelta(days=1)


def _clean(name: str | None) -> str:
    return SWISS.sub("", (name or "").strip()).strip()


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
    conn = srg_store.connect()
    have = {(r[0], r[1]) for r in conn.execute("select channel, airdate from days")}
    todo = []
    for code, ch in channels.items():
        for d in _dates(start, end):
            if (code, d.isoformat()) not in have:
                todo.append((code, ch, d))
    print(f"days to fetch: {len(todo):,} (cached: {len(have):,})", flush=True)

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    done, failed = [0], [0]
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:

        async def one(item):
            code, ch, day = item
            lo = f"{day.isoformat()}T00:00:00%2B02:00"
            hi = f"{(day + dt.timedelta(days=1)).isoformat()}T00:00:00%2B02:00"
            doc = await _get(client, f"{API}/{ch}?from={lo}&to={hi}&pageSize=500")
            if doc is None:
                failed[0] += 1
                return
            with conn:
                conn.execute(
                    "insert or replace into days values (?,?,?,?)",
                    (code, day.isoformat(), int(dt.datetime.now().timestamp()), json.dumps(doc)),
                )
            done[0] += 1
            if done[0] % 500 == 0:
                print(f"  {done[0]:,}/{len(todo):,}", flush=True)

        await _pool(todo, one, concurrency)
    conn.close()
    if failed[0]:
        print(f"WARNING: {failed[0]:,} days failed", flush=True)
    print("done", flush=True)


def build() -> None:
    import polars as pl

    conn = srg_store.connect()
    parts, rows, n = [], [], 0

    def flush():
        nonlocal rows, n
        if not rows:
            return
        part = config.SRG_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(part)
        parts.append(part)
        n += 1
        rows = []

    for code, airdate, body in conn.execute(
        "select channel, airdate, body from days order by channel, airdate"
    ):
        try:
            songs = json.loads(body).get("songList") or []
        except ValueError:
            continue
        parsed = []
        for s in songs:
            stamp = s.get("date")
            artist = _clean((s.get("artist") or {}).get("name"))
            title = (s.get("title") or "").strip()
            if not stamp or not artist or not title:
                continue
            try:
                start = dt.datetime.fromisoformat(stamp)
            except ValueError:
                continue
            parsed.append((int(start.timestamp()), artist, title))
        parsed.sort()
        if not parsed:
            continue
        midnight = int(dt.datetime.fromisoformat(airdate).replace(tzinfo=dt.UTC).timestamp())
        for i, (start, artist, title) in enumerate(parsed):
            nxt = parsed[i + 1] if i + 1 < len(parsed) else None
            rows.append(
                {
                    "station": code,
                    "airdate": airdate,
                    "pid": airdate,
                    "programme": None,
                    "position": i,
                    "offset": max(0, start - midnight),
                    "duration": None,
                    "gap_next": (nxt[0] - start) if nxt else None,
                    "artist": artist,
                    "title": title,
                    "album": None,
                    "release_year": None,
                    "station_tags": [],
                    "artist_mbid": None,
                    "isrc": None,
                }
            )
        if len(rows) >= 100_000:
            flush()
    conn.close()
    flush()
    if not parts:
        print("no days cached yet")
        return
    out = config.SRG_DIR / "plays.parquet"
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

    ap = argparse.ArgumentParser(description="SRG SSR song lists (SRF).")
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2022-12-31")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--stations", default="")
    args = ap.parse_args()
    if args.step == "fetch":
        stations = tuple(c for c in args.stations.split(",") if c) or None
        asyncio.run(fetch(args.start, args.end, args.concurrency, stations))
    else:
        build()


if __name__ == "__main__":
    main()
