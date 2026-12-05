"""Fetch ABC (Triple J) plays and assemble them as ordered sequences.

The ABC music API answers a time-range query with plays ordered by
`played_time`, 100 per request, and each play carries the recording's duration
and its release year. There is no programme grouping, so a day is the unit and
`merge_radio` splits it wherever the gap between one track's end and the next
track's start exceeds two minutes.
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

UA = "spica-transitions/0.1 (local research; contact: rafael@example.com)"
API = "https://music.abcradio.net.au/api/v1/plays/search.json"
STATION = "triplej"
PAGE = 100
CONCURRENCY = 64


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


def _page(client, day: dt.date, offset: int):
    params = {"station": STATION, "from": f"{day}T00:00:00Z",
              "to": f"{day}T23:59:59Z", "limit": PAGE, "offset": offset}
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


def _fetch_day(client, day: dt.date) -> list[dict]:
    """All pages of one day, in order. Sequential on purpose: nesting a second
    thread pool inside the fetch pool deadlocked it."""
    items, offset = [], 0
    while True:
        doc = _page(client, day, offset)
        page = doc.get("items") or []
        items += page
        offset += PAGE
        if not page or len(items) >= (doc.get("total") or 0):
            return items


def fetch(start: str, end: str):
    conn = abc_store.connect()
    done = {r[0] for r in conn.execute("select airdate from days")}
    todo = [d for d in _days(start, end) if d.isoformat() not in done]
    print(f"days to fetch: {len(todo):,} (cached: {len(done):,})", flush=True)

    limits = httpx.Limits(max_connections=CONCURRENCY * 2, max_keepalive_connections=CONCURRENCY)
    with httpx.Client(headers={"User-Agent": UA}, timeout=60, limits=limits) as client:
        def one(day):
            # serialise here: a parsed day is ~30 MB of Python objects, and those
            # would sit in memory until the main thread wrote them
            items = _fetch_day(client, day)
            return day, (json.dumps(items) if items else "")

        # fetch in threads, write from this one: a sqlite connection cannot cross.
        # Write as each day completes — pool.map yields in submission order, so one
        # retrying day would block every finished result behind it.
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            futures = [pool.submit(one, day) for day in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                day, body = fut.result()
                if body:
                    with conn:
                        conn.execute("insert or replace into days values (?,?,?)",
                                     (day.isoformat(), int(time.time()), body))
                if i % 100 == 0:
                    print(f"  days {i:,}/{len(todo):,}", flush=True)
    conn.close()
    print("done", flush=True)


def build() -> None:
    conn = abc_store.connect()
    rows = []
    # Compacted days live in `plays`; days fetched since the last compact still
    # carry their bodies. Merge both, or a rebuild would silently drop whichever
    # one the short-circuit picked.
    seen = set()
    for (airdate, position, offset, artist, title, duration, year) in conn.execute(
            "select airdate, position, offset, artist, title, duration, release_year "
            "from plays order by airdate, position"):
        seen.add((airdate, int(position)))
        rows.append({"station": "abc", "airdate": airdate, "pid": airdate,
                     "programme": None, "position": position, "offset": offset,
                     "duration": duration, "gap_next": None, "artist": artist,
                     "title": title, "artist_mbid": None, "release_year": year})
    for (airdate, body) in conn.execute("select airdate, body from days where body != ''"):
        try:
            items = json.loads(body)
        except json.JSONDecodeError:
            continue
        items.sort(key=lambda x: x.get("played_time") or "")
        parsed = []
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
            parsed.append({
                "offset": int(t.timestamp()), "artist": s["artist"],
                "title": clean_title(s["title"]),
                "duration": rec.get("duration"),
                "year": int(year) if str(year or "").isdigit() else None,
            })
        for i, p in enumerate(parsed):
            if (airdate, i) in seen:
                continue
            gap = None
            if i + 1 < len(parsed) and p["duration"]:
                gap = parsed[i + 1]["offset"] - (p["offset"] + p["duration"])
            rows.append({
                "station": "abc", "airdate": airdate, "pid": airdate, "programme": None,
                "position": i, "offset": p["offset"], "duration": p["duration"],
                "gap_next": gap, "artist": p["artist"], "title": p["title"],
                "artist_mbid": None, "release_year": p["year"],
            })
    conn.close()
    _write(rows)


def _write(rows: list[dict]) -> None:
    if not rows:
        print("no days cached yet")
        return
    df = pl.DataFrame(rows, infer_schema_length=None).sort(["airdate", "position"])
    # gaps are derived here so both paths (raw and compacted) agree
    df = df.with_columns(
        (pl.col("offset").shift(-1).over("airdate") - (pl.col("offset") + pl.col("duration")))
        .alias("gap_next"))
    out = config.ABC_DIR / "plays.parquet"
    df.write_parquet(out)
    print(f"wrote {out}: {df.height:,} plays over {df['airdate'].n_unique():,} days")


def compact() -> None:
    """Replace the raw bodies with the parsed plays, then reclaim the space."""
    conn = abc_store.connect()
    days = conn.execute("select airdate, body from days where body != ''").fetchall()
    print(f"days to compact: {len(days):,}", flush=True)
    for i, (airdate, body) in enumerate(days, 1):
        try:
            items = json.loads(body)
        except json.JSONDecodeError:
            continue
        items.sort(key=lambda x: x.get("played_time") or "")
        rows = []
        for pos, it in enumerate(items):
            s_ = it.get("summary") or {}
            if not s_.get("artist") or not s_.get("title"):
                continue
            try:
                t = dt.datetime.fromisoformat(it["played_time"])
            except Exception:
                continue
            rec = it.get("recording") or {}
            rel = (rec.get("releases") or [{}])[0] or {}
            year = rel.get("release_year")
            rows.append((airdate, pos, int(t.timestamp()), s_["artist"],
                         clean_title(s_["title"]), rec.get("duration"),
                         int(year) if str(year or "").isdigit() else None))
        with conn:
            conn.executemany("insert or replace into plays values (?,?,?,?,?,?,?)", rows)
            conn.execute("update days set body='' where airdate=?", (airdate,))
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
    ap.add_argument("--end", default="2022-12-31")
    a = ap.parse_args()
    if a.step == "fetch":
        fetch(a.start, a.end)
    elif a.step == "compact":
        compact()
    else:
        build()


if __name__ == "__main__":
    main()
