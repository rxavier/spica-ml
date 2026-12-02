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

import config
from sources import bbc_store

UA = "spica-transitions/0.1 (local research; contact: rafael@example.com)"
BASE = "https://www.bbc.co.uk"
# Spotify-style station pids; 6 Music is the one with an indie/alternative remit.
STATIONS = {"bbc6": "p00fzl65"}
CONCURRENCY = 4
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
                await asyncio.sleep(0.1)
                return r.text
            except Exception:
                if attempt == 3:
                    return None
                await asyncio.sleep(min(30, 2**attempt))
    return None


async def fetch(start: str, end: str, stations: dict[str, str] | None = None):
    stations = stations or STATIONS
    conn = bbc_store.connect()
    done_days = {r[0] for r in conn.execute("select airdate from schedules")}
    days = [(s, d) for s in stations for d in _dates(start, end) if d.isoformat() not in done_days]
    print(f"days to fetch: {len(days):,} (cached: {len(done_days):,})", flush=True)

    sem = asyncio.Semaphore(CONCURRENCY)
    limits = httpx.Limits(max_connections=CONCURRENCY, max_keepalive_connections=CONCURRENCY)
    async with httpx.AsyncClient(headers={"User-Agent": UA}, timeout=60,
                                 limits=limits, follow_redirects=True) as client:
        fetched = 0
        for station, d in days:
            url = f"{BASE}/schedules/{stations[station]}/{d:%Y/%m/%d}"
            body = await _get(client, sem, url)
            if body:
                with conn:
                    conn.execute("insert or replace into schedules values (?,?,?)",
                                 (d.isoformat(), int(time.time()), body))
                fetched += 1
            if fetched % 25 == 0 and fetched:
                print(f"  schedules {fetched}/{len(days)}", flush=True)
            await asyncio.sleep(0.1)

        have = {r[0] for r in conn.execute("select pid from segments")}
        pids = []
        for station, d in days:
            row = conn.execute("select body from schedules where airdate=?",
                               (d.isoformat(),)).fetchone()
            if not row:
                continue
            pids += [p for p in set(PID.findall(row[0])) if p not in have]
        pids = sorted(set(pids))
        print(f"programmes to fetch: {len(pids):,}", flush=True)

        async def one(pid):
            body = await _get(client, sem, f"{BASE}/programmes/{pid}/segments.json")
            if body:
                with conn:
                    conn.execute("insert or replace into segments values (?,?,?)",
                                 (pid, int(time.time()), body))
                return 1
            return 0

        got = 0
        for chunk in range(0, len(pids), 50):
            got += sum(await asyncio.gather(*(one(p) for p in pids[chunk:chunk + 50])))
            print(f"  segments {min(chunk + 50, len(pids)):,}/{len(pids):,} ok {got:,}",
                  flush=True)
    conn.close()
    print("done", flush=True)


def _music_segments(body: str):
    """(position, offset, artist, title, artist_mbid) from one segments.json."""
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
        out.append((pos, ev.get("version_offset"), artist, title, mbid))
    return out


def build() -> None:
    """Assemble cached segments into bbc/plays.parquet (music segments only)."""
    conn = bbc_store.connect()
    rows = []
    # airdate comes from the schedule page that referenced the pid
    pid_date: dict[str, str] = {}
    for airdate, body in conn.execute("select airdate, body from schedules"):
        for pid in set(PID.findall(body)):
            pid_date.setdefault(pid, airdate)
    for pid, body in conn.execute("select pid, body from segments"):
        airdate = pid_date.get(pid)
        if not airdate:
            continue
        try:
            title = (json.loads(body).get("programme") or {}).get("display_title")
        except json.JSONDecodeError:
            title = None
        for pos, offset, artist, track, mbid in _music_segments(body):
            rows.append({"station": "bbc6", "airdate": airdate, "pid": pid,
                         "programme": title, "position": pos, "offset": offset,
                         "artist": artist, "title": track, "artist_mbid": mbid})
    conn.close()
    if not rows:
        print("no segments cached yet")
        return
    out = config.BBC_DIR / "plays.parquet"
    pl.DataFrame(rows).sort(["airdate", "pid", "position"]).write_parquet(out)
    df = pl.read_parquet(out)
    print(f"wrote {out}: {df.height:,} segments over {df['pid'].n_unique():,} programmes "
          f"and {df['airdate'].n_unique():,} days")
    print(df.group_by("airdate").len().sort("airdate").head(3))
    print(df.select("artist", "title").head(5))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2022-12-31")
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.start, args.end))
    else:
        build()


if __name__ == "__main__":
    main()
