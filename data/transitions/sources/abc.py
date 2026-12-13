"""Fetch ABC radio plays and assemble them as ordered sequences.

The ABC music API answers a time-range query with plays ordered by
`played_time`, 100 per request, and each play carries the recording's duration
and its release year. It is **per station**: `triplej` is what the corpus already
has, `doublej` is adult-alternative and measured 4.18 usable transitions per 100
plays (see docs/scrape-attempts.md); `jazz`, `country` and `classic` were probed
and fail on AB coverage, so they are not listed.

There is no programme grouping, so a day is the unit and `merge_radio` splits it
wherever the gap between one track's end and the next start exceeds two minutes.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
import polars as pl

from data.common import config

from . import abc_store

UA = "spica-transitions/0.1 (local research)"
API = "https://music.abcradio.net.au/api/v1/plays/search.json"
# API station slug -> source name in the assembled dataset. Triple J keeps the
# historical "abc" name so existing rows and splits stay comparable.
STATIONS = {"triplej": "abc", "doublej": "abcdoublej"}
PAGE = 100
CONCURRENCY = 8  # a day is ~3 MB of JSON; 64 in flight OOMs

FEATURE = re.compile(r"\s*\[(?:ft|feat|featuring)\b[^\]]*\]", re.I)


def clean_title(title: str) -> str:
    """Drop a bracketed feature credit; it belongs to the same recording.

    Triple J decorates about a sixth of its titles as 'Song [Ft. Someone]', which
    defeats an exact artist+title lookup. Version markers like '(Live)' are left
    alone: those are different recordings.
    """
    return FEATURE.sub("", title).strip()


def _days(start: str, end: str):
    d = dt.date.fromisoformat(start)
    stop = dt.date.fromisoformat(end)
    while d < stop:
        yield d
        d += dt.timedelta(days=1)


def _page(client, day: dt.date, offset: int, slug: str):
    params = {
        "station": slug,
        "from": f"{day}T00:00:00Z",
        "to": f"{day}T23:59:59Z",
        "limit": PAGE,
        "offset": offset,
    }
    for attempt in range(4):
        try:
            r = client.get(API, params=params)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(30, 2**attempt))
                continue
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == 3:
                return {}
            time.sleep(min(30, 2**attempt))
    return {}


def _fetch_day(client, day: dt.date, slug: str) -> list[dict]:
    """All pages of one station-day, in order. Sequential on purpose: nesting a
    second thread pool inside the fetch pool deadlocked it."""
    items, offset = [], 0
    while True:
        doc = _page(client, day, offset, slug)
        page = doc.get("items") or []
        items += page
        offset += PAGE
        if not page or len(items) >= (doc.get("total") or 0):
            return items


def fetch(start: str, end: str, stations: list[str] | None = None, concurrency: int = CONCURRENCY):
    slugs = stations or list(STATIONS)
    conn = abc_store.connect()
    done = {(r[0], r[1]) for r in conn.execute("select station, airdate from days")}
    todo = [
        (slug, d) for slug in slugs for d in _days(start, end) if (slug, d.isoformat()) not in done
    ]
    print(f"days to fetch: {len(todo):,} (cached: {len(done):,})", flush=True)

    limits = httpx.Limits(max_connections=concurrency * 2, max_keepalive_connections=concurrency)
    with httpx.Client(headers={"User-Agent": UA}, timeout=60, limits=limits) as client:

        def one(item):
            slug, day = item
            items = _fetch_day(client, day, slug)
            return slug, day, (json.dumps(items) if items else "")

        # Submit in batches: a Future keeps its result alive, and one day's JSON is
        # a few MB, so holding a future per day would pin the whole archive.
        BATCH = 200
        done_n = 0
        for start_i in range(0, len(todo), BATCH):
            chunk = todo[start_i : start_i + BATCH]
            with ThreadPoolExecutor(concurrency) as pool:
                futures = [pool.submit(one, item) for item in chunk]
                for fut in as_completed(futures):
                    slug, day, body = fut.result()
                    if body:
                        with conn:
                            conn.execute(
                                "insert or replace into days values (?,?,?,?)",
                                (slug, day.isoformat(), int(time.time()), body),
                            )
                    done_n += 1
                    if done_n % 100 == 0:
                        print(f"  days {done_n:,}/{len(todo):,}", flush=True)
            del futures
    conn.close()
    print("done", flush=True)


def _parsed(items: list[dict]) -> list[dict]:
    items = sorted(items, key=lambda x: x.get("played_time") or "")
    out = []
    for it in items:
        s = it.get("summary") or {}
        if not s.get("artist") or not s.get("title"):
            continue
        try:
            t = dt.datetime.fromisoformat(it["played_time"])
        except Exception:
            continue
        rec = it.get("recording") or {}
        rel = (rec.get("releases") or [{}])[0] or {}
        year = rel.get("release_year")
        out.append(
            {
                "offset": int(t.timestamp()),
                "artist": s["artist"],
                "title": clean_title(s["title"]),
                "duration": rec.get("duration"),
                "year": int(year) if str(year or "").isdigit() else None,
            }
        )
    return out


def build() -> None:
    """Assemble cached station-days into abc/plays.parquet.

    Written in parts: the archive is ~2.5M rows, which is not worth holding as
    Python dicts before writing once. `compact` sets `body=''` in the same
    transaction that inserts the parsed rows, so a day is either compacted or
    raw and the two passes cannot overlap.
    """
    conn = abc_store.connect()
    parts, buf, n = [], [], 0

    def flush():
        nonlocal buf, n
        if not buf:
            return
        part = config.ABC_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)
        n += 1
        buf = []

    def rows_of(name, airdate, position, offset, artist, title, duration, year):
        return {
            "station": name,
            "airdate": airdate,
            "pid": airdate,
            "programme": None,
            "position": position,
            "offset": offset,
            "duration": duration,
            "gap_next": None,
            "artist": artist,
            "title": title,
            "artist_mbid": None,
            "release_year": year,
        }

    for slug, airdate, position, offset, artist, title, duration, year in conn.execute(
        "select station, airdate, position, offset, artist, title, duration, "
        "release_year from plays order by station, airdate, position"
    ):
        buf.append(
            rows_of(
                STATIONS.get(slug, slug), airdate, position, offset, artist, title, duration, year
            )
        )
        if len(buf) >= 100_000:
            flush()
    for slug, airdate, body in conn.execute(
        "select station, airdate, body from days where body != ''"
    ):
        try:
            items = json.loads(body)
        except json.JSONDecodeError:
            continue
        name = STATIONS.get(slug, slug)
        for i, p in enumerate(_parsed(items)):
            buf.append(
                rows_of(
                    name, airdate, i, p["offset"], p["artist"], p["title"], p["duration"], p["year"]
                )
            )
            if len(buf) >= 100_000:
                flush()
    conn.close()
    flush()
    _write(parts)


def _write(parts: list) -> None:
    if not parts:
        print("no days cached yet")
        return
    df = pl.scan_parquet([str(p) for p in parts]).collect().sort(["station", "airdate", "position"])
    # gaps are derived here so both paths (raw and compacted) agree
    df = df.with_columns(
        (
            pl.col("offset").shift(-1).over(["station", "airdate"])
            - (pl.col("offset") + pl.col("duration"))
        ).alias("gap_next")
    )
    out = config.ABC_DIR / "plays.parquet"
    df.write_parquet(out)
    for p in parts:
        p.unlink()
    print(f"wrote {out}: {df.height:,} plays over {df['pid'].n_unique():,} station-days")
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


def compact() -> None:
    """Replace the raw bodies with the parsed plays, then reclaim the space."""
    conn = abc_store.connect()
    days = conn.execute("select station, airdate, body from days where body != ''").fetchall()
    print(f"days to compact: {len(days):,}", flush=True)
    for i, (slug, airdate, body) in enumerate(days, 1):
        try:
            items = json.loads(body)
        except json.JSONDecodeError:
            continue
        rows = [
            (slug, airdate, pos, p["offset"], p["artist"], p["title"], p["duration"], p["year"])
            for pos, p in enumerate(_parsed(items))
        ]
        with conn:
            conn.executemany("insert or replace into plays values (?,?,?,?,?,?,?,?)", rows)
            conn.execute("update days set body='' where station=? and airdate=?", (slug, airdate))
        if i % 200 == 0:
            print(f"  {i:,}/{len(days):,}", flush=True)
    print("vacuuming", flush=True)
    conn.execute("VACUUM")
    conn.close()
    print("done", flush=True)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "build", "compact"])
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument(
        "--end",
        default="2022-12-31",
        help="exclusive: the API windows are per day and the last day is dropped",
    )
    ap.add_argument("--stations", nargs="*", default=list(STATIONS))
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    a = ap.parse_args()
    if a.step == "fetch":
        fetch(a.start, a.end, a.stations, a.concurrency)
    elif a.step == "compact":
        compact()
    else:
        build()


if __name__ == "__main__":
    main()
