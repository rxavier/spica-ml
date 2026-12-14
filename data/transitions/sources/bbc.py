"""Fetch BBC radio programme tracklists into SQLite, and assemble them as plays.

The BBC publishes, per programme, a `segments.json` whose `segment_events` are
ordered by broadcast offset and carry `artist`, `track_title`, and the artist's
MusicBrainz id. That is a DJ-curated sequence: a human chose what to play next.

Enumerating programmes goes through the daily schedule page for a station:

    /schedules/<station-pid>/YYYY/MM/DD   -> programme pids
    /programmes/<pid>/segments.json       -> ordered music segments

Both pages are cached, so re-running is resumable and cheap. Nothing here joins
the main dataset yet: it writes `bbc/plays.parquet`, one row per music segment.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from datetime import date, timedelta

import httpx
import polars as pl

from data.common import config

from . import bbc_store

UA = "spica-transitions/0.1 (local research)"
BASE = "https://www.bbc.co.uk"
# Station pids. 6 Music is the indie/alternative station; 1Xtra carries
# hip-hop/R&B and the Asian Network carries South Asian music, which the rest
# of the corpus barely represents.
# 1Xtra and Asian Network use the same route and their pids are verified, but
# they were probed and rejected: 1.27 and 0.00 usable transitions per 100 plays
# (see docs/scrape-attempts.md). Fetch them explicitly if that changes.
STATIONS = {"bbc6": "p00fzl65", "bbc1": "p00fzl86", "bbc2": "p00fzl8v"}
CONCURRENCY = 12
PID = re.compile(r"/programmes/([a-z0-9]{7,10})")


def _dates(start: str, end: str):
    d, stop = date.fromisoformat(start), date.fromisoformat(end)
    while d <= stop:
        yield d
        d += timedelta(days=1)


async def _get(client, sem, url):
    async with sem:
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


async def _pool(items, fn):
    """Run fn over items with a fixed number of workers, no batch barriers."""
    it = iter(items)

    async def worker():
        for x in it:
            await fn(x)

    await asyncio.gather(*(worker() for _ in range(CONCURRENCY)))


async def fetch(start: str, end: str, stations: dict[str, str] | None = None):
    stations = stations or STATIONS
    conn = bbc_store.connect()
    done = {(r[0], r[1]) for r in conn.execute("select station, airdate from schedules")}
    days = [(s, d) for s in stations for d in _dates(start, end) if (s, d.isoformat()) not in done]
    print(f"days to fetch: {len(days):,} (cached: {len(done):,})", flush=True)

    limits = httpx.Limits(max_connections=CONCURRENCY, max_keepalive_connections=CONCURRENCY)
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:
        sem = asyncio.Semaphore(CONCURRENCY)
        seen = [0]

        async def one_day(item):
            station, d = item
            body = await _get(client, sem, f"{BASE}/schedules/{stations[station]}/{d:%Y/%m/%d}")
            if body:
                with conn:
                    conn.execute(
                        "insert or replace into schedules values (?,?,?,?)",
                        (station, d.isoformat(), int(time.time()), body),
                    )
            seen[0] += 1
            if seen[0] % 500 == 0:
                print(f"  schedules {seen[0]}/{len(days)}", flush=True)

        await _pool(days, one_day)

        have = {r[0] for r in conn.execute("select pid from segments")}
        pids: set[str] = set()
        marks = ",".join("?" for _ in stations)
        for (body,) in conn.execute(
            f"select body from schedules where station in ({marks})", list(stations)
        ):
            pids.update(PID.findall(body))
        pids = sorted(p for p in pids if p not in have)
        print(f"programmes to fetch: {len(pids):,}", flush=True)

        ok = [0]

        async def one_prog(pid):
            body = await _get(client, sem, f"{BASE}/programmes/{pid}/segments.json")
            if body:
                with conn:
                    conn.execute(
                        "insert or replace into segments values (?,?,?)",
                        (pid, int(time.time()), body),
                    )
                ok[0] += 1
            seen[0] += 1
            if seen[0] % 500 == 0:
                print(f"  segments {seen[0] - len(days):,}/{len(pids):,} ok {ok[0]:,}", flush=True)

        seen[0] = 0
        await _pool(pids, one_prog)
    conn.close()
    print("done", flush=True)


def _music_segments(body: str):
    """(offset, duration, artist, title, artist_mbid) from one segments.json."""
    try:
        doc = json.loads(body)
    except json.JSONDecodeError:
        return []
    out = []
    for pos, ev in enumerate(doc.get("segment_events") or []):
        seg = ev.get("segment", ev)
        if seg.get("type") != "music":
            continue
        artist = seg.get("artist")
        mbid = None
        artists = seg.get("artists") or []
        if artists:
            artist = artist or artists[0].get("name")
            mbid = artists[0].get("musicbrainz_gid")
        title = seg.get("track_title")
        if not title:
            titles = seg.get("titles") or []
            title = titles[0].get("title") if titles else seg.get("title")
        if not artist or not title:
            continue
        out.append((ev.get("version_offset"), seg.get("duration"), artist, title, mbid))
    return out


def build() -> None:
    """Assemble cached segments into bbc/plays.parquet (music segments only).

    Written in chunks: 50k programmes is over a million rows, which is not worth
    holding in Python before writing once.
    """
    conn = bbc_store.connect()
    if conn.execute("select count(*) from plays").fetchone()[0]:
        rows = [
            dict(
                zip(
                    (
                        "station",
                        "airdate",
                        "pid",
                        "programme",
                        "position",
                        "offset",
                        "duration",
                        "gap_next",
                        "artist",
                        "title",
                        "artist_mbid",
                    ),
                    r,
                )
            )
            for r in conn.execute(
                "select station, airdate, pid, programme, position, "
                "offset, duration, gap_next, artist, title, artist_mbid "
                "from plays order by station, airdate, pid, position"
            )
        ]
        conn.close()
        _write(rows)
        return
    pid_meta: dict[str, tuple[str, str]] = {}
    for station, airdate, body in conn.execute("select station, airdate, body from schedules"):
        for pid in set(PID.findall(body)):
            pid_meta.setdefault(pid, (station, airdate))

    parts = []
    buf: list[dict] = []
    n = 0
    for pid, body in conn.execute("select pid, body from segments"):
        meta = pid_meta.get(pid)
        if not meta:
            continue
        station, airdate = meta
        try:
            title = (json.loads(body).get("programme") or {}).get("display_title")
        except json.JSONDecodeError:
            title = None
        segs = _music_segments(body)
        if not segs:
            continue
        segs.sort(key=lambda x: (x[0] is None, x[0] or 0))
        for i, (offset, duration, artist, track, mbid) in enumerate(segs):
            gap = None
            if i + 1 < len(segs) and offset is not None and segs[i + 1][0] is not None and duration:
                gap = segs[i + 1][0] - (offset + duration)
            buf.append(
                {
                    "station": station,
                    "airdate": airdate,
                    "pid": pid,
                    "programme": title,
                    "position": i,
                    "offset": offset,
                    "duration": duration,
                    "gap_next": gap,
                    "artist": artist,
                    "title": track,
                    "artist_mbid": mbid,
                }
            )
        if len(buf) >= 100_000:
            part = config.BBC_DIR / f"part-{n:04d}.parquet"
            pl.DataFrame(buf).write_parquet(part)
            parts.append(part)
            n += 1
            buf.clear()
    conn.close()

    if buf:
        part = config.BBC_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(buf).write_parquet(part)
        parts.append(part)
    buf.clear()
    if not parts:
        print("no segments cached yet")
        return

    out = config.BBC_DIR / "plays.parquet"
    (
        pl.scan_parquet([str(p) for p in parts])
        .sort(["airdate", "pid", "position"])
        .sink_parquet(out)
    )
    for p in parts:
        p.unlink()

    df = pl.read_parquet(out, columns=["airdate", "pid"])
    print(
        f"wrote {out}: {df.height:,} segments over {df['pid'].n_unique():,} programmes "
        f"and {df['airdate'].n_unique():,} days"
    )
    print(pl.read_parquet(out, columns=["airdate", "pid", "artist", "title"]).head(5))

    from data.transitions.sources.resolve import finalize

    finalize(out)


def compact() -> None:
    """Move the tracklists out of the cached pages into `plays`, then reclaim."""
    conn = bbc_store.connect()
    if conn.execute("select count(*) from plays").fetchone()[0]:
        print("already compacted")
        conn.close()
        return
    meta: dict[str, tuple[str, str]] = {}
    for station, airdate, body in conn.execute("select station, airdate, body from schedules"):
        for pid in set(PID.findall(body)):
            meta.setdefault(pid, (station, airdate))
    print(f"programmes: {len(meta):,}", flush=True)
    with conn:
        conn.executemany(
            "insert or replace into programmes values (?,?,?)",
            [(pid, s_, a) for pid, (s_, a) in meta.items()],
        )

    n = 0
    buf = []
    for pid, body in conn.execute("select pid, body from segments"):
        m = meta.get(pid)
        if not m:
            continue
        station, airdate = m
        segs = _music_segments(body)
        if not segs:
            continue
        segs.sort(key=lambda x: (x[0] is None, x[0] or 0))
        for i, (offset, duration, artist, track, mbid) in enumerate(segs):
            gap = None
            if i + 1 < len(segs) and offset is not None and segs[i + 1][0] is not None and duration:
                gap = segs[i + 1][0] - (offset + duration)
            buf.append((station, airdate, pid, None, i, offset, duration, gap, artist, track, mbid))
        n += 1
        if len(buf) >= 50_000:
            with conn:
                conn.executemany("insert or replace into plays values (?,?,?,?,?,?,?,?,?,?,?)", buf)
            buf.clear()
        if n % 5000 == 0:
            print(f"  programmes {n:,}", flush=True)
    if buf:
        with conn:
            conn.executemany("insert or replace into plays values (?,?,?,?,?,?,?,?,?,?,?)", buf)
    print("clearing bodies", flush=True)
    with conn:
        conn.execute("update schedules set body=''")
        conn.execute("update segments set body=''")
    print("vacuuming", flush=True)
    conn.execute("VACUUM")
    conn.close()
    print("done", flush=True)


def _write(rows: list[dict]) -> None:
    out = config.BBC_DIR / "plays.parquet"
    df = pl.DataFrame(rows, infer_schema_length=None)
    print(f"wrote {out}: {df.height:,} plays over {df['pid'].n_unique():,} programmes", flush=True)
    df.sort(["station", "airdate", "pid", "position"]).write_parquet(out)

    from data.transitions.sources.resolve import finalize

    finalize(out)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "build", "compact"])
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2022-12-31")
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.start, args.end))
    elif args.step == "compact":
        compact()
    else:
        build()


if __name__ == "__main__":
    main()
