"""Fetch WXYC flowsheets and assemble them as ordered plays.

WXYC (Chapel Hill) publishes its flowsheet as JSON: a range query returns the
shows and their entries, each entry carrying `show_id`, `play_order`, `add_time`,
`entry_type`, artist, title, album, release year, label, genres and styles. Only
`entry_type == "track"` is music.

Ordering is explicit (`play_order` within a show). There is no duration field, so
the gap kept here is the interval between consecutive *starts*; `merge_bbc`
applies a per-station window, wider for WXYC than for the BBC silence gap.
"""

from __future__ import annotations

import datetime as dt
import json
import time

import httpx
import polars as pl

from data.common import config

from . import wxyc_store

UA = "spica-transitions/0.1 (local research)"
API = "https://api.wxyc.org/flowsheet/range"
WINDOW_DAYS = 7
CONCURRENCY = 6


def _windows(start: str, end: str):
    d = dt.date.fromisoformat(start)
    stop = dt.date.fromisoformat(end)
    while d < stop:
        yield d
        d += dt.timedelta(days=WINDOW_DAYS)


def _ms(d: dt.date) -> int:
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.UTC).timestamp() * 1000)


def fetch(start: str, end: str):
    conn = wxyc_store.connect()
    done = {r[0] for r in conn.execute("select start_ms from windows")}
    todo = [_ms(d) for d in _windows(start, end) if _ms(d) not in done]
    print(f"windows to fetch: {len(todo):,} (cached: {len(done):,})", flush=True)

    limits = httpx.Limits(max_connections=CONCURRENCY, max_keepalive_connections=CONCURRENCY)
    ok = [0]
    with httpx.Client(headers={"User-Agent": UA}, timeout=60, limits=limits) as client:
        for i, s in enumerate(todo, 1):
            params = {"start": s, "end": s + WINDOW_DAYS * 86400 * 1000}
            for attempt in range(4):
                try:
                    r = client.get(API, params=params)
                    if r.status_code == 429 or r.status_code >= 500:
                        time.sleep(min(30, 2**attempt))
                        continue
                    r.raise_for_status()
                    with conn:
                        conn.execute(
                            "insert or replace into windows values (?,?,?)",
                            (s, int(time.time()), r.text),
                        )
                    ok[0] += 1
                    break
                except Exception:
                    time.sleep(min(30, 2**attempt))
            if i % 50 == 0:
                print(f"  windows {i:,}/{len(todo):,} ok {ok[0]:,}", flush=True)
    conn.close()
    print("done", flush=True)


def build() -> None:
    conn = wxyc_store.connect()
    if conn.execute("select count(*) from plays").fetchone()[0]:
        keys = (
            "airdate",
            "pid",
            "programme",
            "position",
            "offset",
            "duration",
            "gap_next",
            "artist",
            "title",
            "release_year",
            "station_tags",
        )
        rows = [
            dict(zip(keys, r), station="wxyc", artist_mbid=None)
            for r in conn.execute(
                "select airdate, pid, programme, position, offset, "
                "duration, gap_next, artist, title, release_year, "
                "station_tags from plays order by airdate, pid, position"
            )
        ]
        for r in rows:
            r["station_tags"] = json.loads(r["station_tags"]) if r["station_tags"] else []
        conn.close()
        _write(rows)
        return
    rows = []
    for (body,) in conn.execute("select body from windows"):
        try:
            doc = json.loads(body)
        except json.JSONDecodeError:
            continue
        shows = {s["id"]: s for s in doc.get("shows") or []}
        by_show: dict[int, list] = {}
        for e in doc.get("entries") or []:
            if (e.get("entry_type") or "track") != "track":
                continue
            if not e.get("artist_name") or not e.get("track_title"):
                continue
            by_show.setdefault(e.get("show_id"), []).append(e)
        for show_id, entries in by_show.items():
            entries.sort(key=lambda x: x.get("play_order") or 0)
            show = shows.get(show_id) or {}
            for i, e in enumerate(entries):
                stamp = e.get("add_time")
                try:
                    start = dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                except Exception:
                    continue
                gap = None
                if i + 1 < len(entries):
                    nxt = entries[i + 1].get("add_time")
                    try:
                        n2 = dt.datetime.fromisoformat(nxt.replace("Z", "+00:00"))
                        gap = int((n2 - start).total_seconds())
                    except Exception:
                        gap = None
                rows.append(
                    {
                        "station": "wxyc",
                        "airdate": start.date().isoformat(),
                        "pid": str(show_id),
                        "programme": show.get("show_name") or show.get("dj_name"),
                        "position": int(e.get("play_order") or i),
                        "offset": int(start.timestamp()),
                        "duration": None,
                        "gap_next": gap,
                        "artist": e["artist_name"],
                        "title": e["track_title"],
                        "artist_mbid": None,
                        "release_year": e.get("release_year"),
                        "station_tags": [
                            str(t)
                            for t in (e.get("styles") or []) + (e.get("genres") or [])
                            if str(t).strip().lower() != "non-music"
                        ],
                    }
                )
    conn.close()
    _write(rows)


def compact() -> None:
    """Move plays out of the cached windows into `plays`, then reclaim."""
    conn = wxyc_store.connect()
    if conn.execute("select count(*) from plays").fetchone()[0]:
        print("already compacted")
        conn.close()
        return
    buf = []
    for i, (body,) in enumerate(conn.execute("select body from windows"), 1):
        try:
            doc = json.loads(body)
        except json.JSONDecodeError:
            continue
        shows = {s_["id"]: s_ for s_ in doc.get("shows") or []}
        by_show: dict = {}
        for e in doc.get("entries") or []:
            if (e.get("entry_type") or "track") != "track":
                continue
            if not e.get("artist_name") or not e.get("track_title"):
                continue
            by_show.setdefault(e.get("show_id"), []).append(e)
        for show_id, entries in by_show.items():
            entries.sort(key=lambda x: x.get("play_order") or 0)
            show = shows.get(show_id) or {}
            rows = []
            for e in entries:
                try:
                    start = dt.datetime.fromisoformat(str(e.get("add_time")).replace("Z", "+00:00"))
                except Exception:
                    continue
                rows.append((start, e))
            for j, (start, e) in enumerate(rows):
                gap = int((rows[j + 1][0] - start).total_seconds()) if j + 1 < len(rows) else None
                tags = [
                    str(t)
                    for t in (e.get("styles") or []) + (e.get("genres") or [])
                    if str(t).strip().lower() != "non-music"
                ]
                buf.append(
                    (
                        start.date().isoformat(),
                        str(show_id),
                        show.get("show_name") or show.get("dj_name"),
                        int(e.get("play_order") or j),
                        int(start.timestamp()),
                        None,
                        gap,
                        e["artist_name"],
                        e["track_title"],
                        e.get("release_year"),
                        json.dumps(tags) if tags else None,
                    )
                )
        if len(buf) >= 50_000:
            with conn:
                conn.executemany("insert or replace into plays values (?,?,?,?,?,?,?,?,?,?,?)", buf)
            buf.clear()
        if i % 50 == 0:
            print(f"  windows {i:,}", flush=True)
    if buf:
        with conn:
            conn.executemany("insert or replace into plays values (?,?,?,?,?,?,?,?,?,?,?)", buf)
    print("clearing bodies", flush=True)
    with conn:
        conn.execute("update windows set body=''")
    print("vacuuming", flush=True)
    conn.execute("VACUUM")
    conn.close()
    print("done", flush=True)


def _write(rows: list[dict]) -> None:
    out = config.WXYC_DIR / "plays.parquet"
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.sort(["airdate", "pid", "position"]).write_parquet(out)
    print(
        f"wrote {out}: {df.height:,} plays over {df['pid'].n_unique():,} shows "
        f"and {df['airdate'].n_unique():,} days"
    )

    from data.transitions.sources.resolve import finalize

    finalize(out)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "build", "compact"])
    ap.add_argument("--start", default="2010-01-01")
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
