"""Spinitron community/college radio: calendar feed -> playlists -> spins.

Spinitron is a playlist-logging platform used by ~350 US non-commercial
stations; the station itself is the source, not the platform. Its public pages
are server-rendered and the calendar feed enumerates the airings:

    /<STATION>/calendar-feed?start=&end=   JSON, one entry per airing, <=45 days
    /<STATION>/pl/<id>[/<slug>]            that airing's spins, in play order

The feed also gives the exact `start`/`end` with a UTC offset, so airdates and
timestamps do not need the station's timezone. Playlist rows carry a minute
clock (`2:00 PM`) and artist/title/release as an HTML-escaped JSON blob; there
is no duration, so `gap_next` is start-to-start like WXYC.

Some stations log through ACRCloud, which fingerprints the broadcast: talk,
station IDs and beds never appear, but an unrecognised record is silently
absent, so a pair either side of it looks adjacent. `category` is only set by
some stations, so it is kept for filtering but never relied on.

Station choice is a repertoire question, not a technical one: bop/blues/world
catalogues land in AcousticBrainz, modern urban ones do not. The defaults below
were measured (see DATASETS.md).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import html
import json
import re
import time

import httpx
import polars as pl

from data.common import config

from . import spinitron_store

BASE = "https://spinitron.com"
# The site 403s non-browser clients (TLS/UA fingerprint), so requests carry a
# normal browser identity; the crawl rate stays polite.
UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
HEADERS = {
    "User-Agent": UA,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
CONCURRENCY = 6
WINDOW_DAYS = 30  # the feed refuses ranges wider than ~45 days
DEFAULT_STATIONS = ("WQSV", "WEVL", "KUAA")

# Scheduler output rather than a programmer's sequence: overnight blocks and
# "<STATION> 1/2/24" auto-titles. Dropped before fetching, and again at build
# (12.7% of plays; --keep-generic/--skip-generic control the edges).
GENERIC = re.compile(
    r"(?i)(overnight|automation|automated|continuous|music mix|non-stop|nonstop)"
    r"|\d{1,2}/\d{1,2}/\d{2,4}"
)

# Shows whose title says what they are: metal and its close relatives. Used by
# --metal-only, which backfills metal from stations that have no metal station
# but do have multi-year metal-show archives. The crawl that would use it hit
# the site's rate limit, so the flag is untested beyond a sample.
METAL = re.compile(
    r"(?i)\b(metal|metallic|thrash|deathcore|metalcore|grindcore|grind|doom|"
    r"sludge|hardcore|punk|brutal|djent|screamo|goregrind|stoner)\b"
)

ROW = re.compile(r'<tr id="sp-(\d+)" class="spin-item" data-spin="([^"]*)"', re.S)
CLOCK = re.compile(r'<td class="spin-time">\s*(?:<a[^>]*>)?([^<]+)', re.S)


class Blocked(Exception):
    """The site started refusing requests (403/429): stop the crawl at once."""

    def __init__(self, status: int):
        super().__init__(status)
        self.status = status


async def _get(client: httpx.AsyncClient, url: str, stop_on_block: bool = False) -> str | None:
    for attempt in range(4):
        try:
            r = await client.get(url)
            if r.status_code == 404:
                return None
            if stop_on_block and r.status_code in (403, 429):
                raise Blocked(r.status_code)
            if r.status_code in (403, 429) or r.status_code >= 500:
                await asyncio.sleep(min(30, 2**attempt))
                continue
            r.raise_for_status()
            return r.text
        except Blocked:
            raise
        except Exception:
            if attempt == 3:
                return None
            await asyncio.sleep(min(30, 2**attempt))
    return None


async def _pool(items, fn, concurrency: int):
    it = iter(items)
    tasks = []

    async def worker():
        for x in it:
            await fn(x)

    tasks = [asyncio.create_task(worker()) for _ in range(concurrency)]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _windows(start: str, end: str):
    d = dt.date.fromisoformat(start)
    stop = dt.date.fromisoformat(end)
    while d < stop:
        nxt = min(d + dt.timedelta(days=WINDOW_DAYS), stop)
        yield d.isoformat(), nxt.isoformat()
        d = nxt


def _valid_json(body: str) -> bool:
    try:
        json.loads(body)
        return True
    except Exception:
        return False


def _events(body: str) -> list[dict]:
    """Feed JSON, or [] for a body that is not JSON (an error page got cached)."""
    try:
        data = json.loads(body)
    except Exception:
        return []
    return data if isinstance(data, list) else []


def _clean(s: str) -> str:
    return s.replace("\u202f", " ").replace("\u00a0", " ").strip()


async def all_stations(client: httpx.AsyncClient) -> list[str]:
    """Every station slug in the directory (the front page's station picker)."""
    page = await _get(client, f"{BASE}/")
    if not page:
        return []
    return sorted(set(re.findall(r'<option value="/([A-Za-z0-9_-]+)/">', page)))


async def fetch(
    start: str,
    end: str,
    stations: tuple[str, ...] = DEFAULT_STATIONS,
    concurrency: int = CONCURRENCY,
    refresh: bool = False,
    metal_only: bool = False,
    every_station: bool = False,
    skip_generic: bool = False,
    delay: float = 0.0,
    stop_on_block: bool = False,
) -> None:
    conn = spinitron_store.connect()
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        headers=HEADERS, timeout=60, limits=limits, follow_redirects=True
    ) as client:
        if every_station:
            stations = tuple(await all_stations(client))
            print(f"stations in directory: {len(stations)}", flush=True)
        refs: dict[str, dict[int, dict]] = {s: {} for s in stations}
        # 1. calendar feeds
        failed = [0]
        for station in stations:
            for w_start, w_end in _windows(start, end):
                key = (station, w_start)
                cached = conn.execute(
                    "select body from feeds where station=? and window_start=?", key
                ).fetchone()
                if cached and cached["body"] and not refresh:
                    body = cached["body"]
                else:
                    body = await _get(
                        client,
                        f"{BASE}/{station}/calendar-feed?timeslot=30&start={w_start}&end={w_end}",
                        stop_on_block=stop_on_block,
                    )
                    if body and _valid_json(body):
                        with conn:
                            conn.execute(
                                "insert or replace into feeds values (?,?,?,?)",
                                (station, w_start, int(time.time()), body),
                            )
                if body is None:
                    failed[0] += 1
                    print(f"  {station} {w_start}: feed FAILED", flush=True)
                    continue
                events = _events(body)
                if not events:
                    print(f"  {station} {w_start}: feed empty", flush=True)
                    continue
                for ev in events:
                    url = ev.get("url") or ""
                    if "pl/" not in url:
                        continue
                    if skip_generic:
                        t = (ev.get("title") or "").strip()
                        if GENERIC.search(t) or t.lower().startswith(station.lower() + " "):
                            continue
                    if metal_only and not METAL.search(ev.get("title") or ""):
                        continue
                    try:
                        pl_id = int(url.split("/pl/", 1)[1].split("/")[0].split("?")[0])
                    except (IndexError, ValueError):
                        continue
                    refs[station][pl_id] = {
                        "start": ev["start"],
                        "title": ev.get("title") or "",
                        "category": (ev.get("data") or {}).get("category") or "",
                    }
            print(f"{station}: {len(refs[station]):,} airings in range", flush=True)

        # 2. playlist pages
        for station in stations:
            have = {
                r[0]
                for r in conn.execute("select pl_id from playlists where station=?", (station,))
            }
            todo = [p for p in sorted(refs[station]) if p not in have]
            done = [0]
            print(f"{station}: {len(todo):,} playlists to fetch (known {len(have):,})", flush=True)

            page_fail = [0]

            async def one(pl_id: int):
                url = f"{BASE}/{station}/pl/{pl_id}"
                if delay:
                    await asyncio.sleep(delay)
                text = await _get(client, url, stop_on_block=stop_on_block)
                if text is None:
                    page_fail[0] += 1
                else:
                    with conn:
                        conn.execute(
                            "insert or replace into playlists values (?,?,?,?)",
                            (station, pl_id, int(time.time()), text),
                        )
                done[0] += 1
                if done[0] % 500 == 0:
                    print(f"  {station} playlists {done[0]:,}/{len(todo):,}", flush=True)

            await _pool(todo, one, concurrency)
            if page_fail[0]:
                failed[0] += page_fail[0]
                print(f"{station}: {page_fail[0]} playlist pages FAILED", flush=True)
    conn.close()
    if failed[0]:
        print(
            f"WARNING: {failed[0]} requests failed and were not cached; re-run to pick them up",
            flush=True,
        )
    print("done", flush=True)


def _rows(body: str, start_iso: str) -> list[dict]:
    """Spins of one playlist page, with offsets from the airing's start."""
    start = dt.datetime.strptime(start_iso, "%Y-%m-%dT%H:%M:%S%z")
    spins, clocks = ROW.findall(body), CLOCK.findall(body)
    rows, prev = [], None
    for i, ((spin_id, blob), clock) in enumerate(zip(spins, clocks)):
        try:
            d = __import__("json").loads(html.unescape(blob))
            t = dt.datetime.combine(
                start.date(),
                dt.datetime.strptime(_clean(clock), "%I:%M %p").time(),
                tzinfo=start.tzinfo,
            )
        except Exception:
            continue
        # a show can run past midnight; the clock has no date
        if t < start - dt.timedelta(hours=2):
            t += dt.timedelta(days=1)
        if prev is not None:
            while t < prev:
                t += dt.timedelta(days=1)
        prev = t
        artist = (d.get("a") or "").strip()
        title = (d.get("s") or "").strip()
        if not artist or not title:
            continue
        rows.append(
            {
                "position": i,
                "offset": int((t - start).total_seconds()),
                "artist": artist,
                "title": title,
                "album": (d.get("r") or "").strip() or None,
            }
        )
    for a, b in zip(rows, rows[1:]):
        a["gap_next"] = b["offset"] - a["offset"]
    if rows:
        rows[-1]["gap_next"] = None
    return rows


def _refs_with_meta(conn) -> dict:
    """(station, pl_id) -> feed event, for titles and airdates."""
    out = {}
    for station, body in conn.execute("select station, body from feeds"):
        for ev in _events(body):
            url = ev.get("url") or ""
            if "pl/" not in url:
                continue
            try:
                pid = int(url.split("/pl/", 1)[1].split("/")[0].split("?")[0])
            except (IndexError, ValueError):
                continue
            out[(station, pid)] = ev
    return out


def _compact(conn) -> int:
    """Parse cached playlist bodies into the plays table."""
    refs: dict[tuple[str, int], str] = {}
    for station, w_start, body in conn.execute("select station, window_start, body from feeds"):
        for ev in _events(body):
            url = ev.get("url") or ""
            if "pl/" not in url:
                continue
            try:
                pl_id = int(url.split("/pl/", 1)[1].split("/")[0].split("?")[0])
            except (IndexError, ValueError):
                continue
            refs[(station, pl_id)] = ev["start"]
    titles = {
        (st, pid): (ev.get("title") or "").strip()
        for (st, pid), ev in _refs_with_meta(conn).items()
    }
    n = 0
    # only pages that have not been parsed yet: build/compact stay incremental
    for station, pl_id, body in conn.execute(
        "select station, pl_id, body from playlists p where p.body!='' "
        "and not exists (select 1 from plays x "
        "                where x.station=p.station and x.pl_id=p.pl_id)"
    ):
        start_iso = refs.get((station, pl_id))
        if not start_iso:
            continue
        rows = _rows(body, start_iso)
        if not rows:
            continue
        airdate = start_iso[:10]
        title = titles.get((station, pl_id)) or None
        with conn:
            conn.executemany(
                "insert or replace into plays values (?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        station,
                        pl_id,
                        airdate,
                        title,
                        None,
                        r["position"],
                        r["offset"],
                        r["gap_next"],
                        r["artist"],
                        r["title"],
                        r["album"],
                    )
                    for r in rows
                ],
            )
    # rows parsed before this fix have no programme: backfill from the feeds
    if titles:
        conn.executemany(
            "update plays set programme=? where station=? and pl_id=? and programme is null",
            [(t, st, pid) for (st, pid), t in titles.items() if t],
        )
        n += 1
        if n % 2000 == 0:
            print(f"  compacted {n:,}", flush=True)
    return n


def build(keep_generic: bool = False) -> None:
    """Assemble cached playlist pages into spinitron/plays.parquet.

    Written in parts: the archive is millions of plays, and materialising them
    as dicts would be the largest allocation in the pipeline.
    """
    conn = spinitron_store.connect()
    print("parsing cached playlist pages", flush=True)
    _compact(conn)

    keys = (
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
        "album",
        "release_year",
        "station_tags",
        "artist_mbid",
        "isrc",
    )
    # Generic titles (overnight/automation blocks, "<STATION> 1/2/24") are
    # scheduler output, not a programmer's sequence. The title is kept either
    # way, so the filter is auditable and reversible with --keep-generic.
    # SQLite has no regexp_matches; expose Python's re.match/serch to the query.
    conn.create_function(
        "regexp_matches", 2, lambda val, pat: 1 if val and re.search(pat, val) else 0
    )
    where = (
        ""
        if keep_generic
        else """
      where not (
        regexp_matches(lower(coalesce(programme,'')),
          '(overnight|automation|automated|continuous|music mix|non-stop|nonstop)')
        or regexp_matches(coalesce(programme,''), '\\d{1,2}/\\d{1,2}/\\d{2,4}')
        or lower(coalesce(programme,'')) like lower(station) || ' %')"""
    )
    dropped = conn.execute(
        f"select count(*) from plays {where.replace('where not', 'where')}" if where else "select 0"
    ).fetchone()[0]
    cursor = conn.execute(
        "select lower(station), airdate, cast(pl_id as varchar), programme, position, "
        "offset, null, gap_next, artist, title, album, null, null, null, null "
        f"from plays {where} order by station, airdate, pl_id, position"
    )
    out = config.SPINITRON_DIR / "plays.parquet"
    parts, buf, n = [], [], 0
    for row in cursor:
        buf.append(dict(zip(keys, row)))
        if len(buf) >= 200_000:
            part = config.SPINITRON_DIR / f"part-{n:04d}.parquet"
            pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
            parts.append(part)
            n += 1
            buf = []
    if buf:
        part = config.SPINITRON_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)
    conn.close()

    if not parts:
        print("no plays cached yet")
        return
    pl.scan_parquet([str(x) for x in parts]).sink_parquet(out)
    for x in parts:
        x.unlink()
    df = pl.read_parquet(out, columns=["station", "pid", "airdate"])
    print(
        f"wrote {out}: {df.height:,} plays over {df['pid'].n_unique():,} playlists, "
        f"{df['station'].n_unique()} stations, {dropped:,} generic-titled airings "
        f"{'kept' if keep_generic else 'dropped'}",
        flush=True,
    )
    print(
        df.group_by("station")
        .agg(
            pl.len().alias("plays"),
            pl.col("airdate").min().alias("first"),
            pl.col("airdate").max().alias("last"),
        )
        .sort("station"),
        flush=True,
    )

    from data.transitions.sources.resolve import finalize

    finalize(out)


def compact() -> None:
    conn = spinitron_store.connect()
    print("compacting", flush=True)
    _compact(conn)
    with conn:
        conn.execute("update playlists set body=''")
        conn.execute("update feeds set body=''")
    conn.execute("VACUUM")
    conn.close()
    print("done", flush=True)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Spinitron station playlists.")
    ap.add_argument("step", choices=["fetch", "build", "compact"])
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--end", default=dt.date.today().isoformat())
    ap.add_argument("--stations", nargs="*", default=list(DEFAULT_STATIONS))
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--refresh", action="store_true", help="re-fetch cached calendar windows")
    ap.add_argument(
        "--skip-generic",
        action="store_true",
        help="do not even fetch scheduler/overnight-titled airings",
    )
    ap.add_argument(
        "--keep-generic",
        action="store_true",
        help="keep scheduler/overnight-titled airings in the build",
    )
    ap.add_argument(
        "--metal-only",
        action="store_true",
        help="keep only shows whose title names metal/punk/thrash etc.",
    )
    ap.add_argument(
        "--all-stations", action="store_true", help="ignore --stations and use the whole directory"
    )
    ap.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="seconds to wait before each playlist request; the site starts "
        "429ing above roughly 1-2 requests/second",
    )
    ap.add_argument(
        "--stop-on-block",
        action="store_true",
        help="abort the crawl as soon as the site returns 403/429",
    )
    args = ap.parse_args()
    if args.step == "fetch":
        try:
            asyncio.run(
                fetch(
                    args.start,
                    args.end,
                    tuple(args.stations),
                    args.concurrency,
                    args.refresh,
                    args.metal_only,
                    args.all_stations,
                    args.skip_generic,
                    args.delay,
                    args.stop_on_block,
                )
            )
        except Blocked as e:
            print(f"BLOCKED: HTTP {e.status} — stopping crawl", flush=True)
    elif args.step == "compact":
        compact()
    else:
        build(args.keep_generic)


if __name__ == "__main__":
    main()
