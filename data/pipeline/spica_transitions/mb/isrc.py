"""Resolve Deezer ISRCs to MusicBrainz recording MBIDs.

MusicBrainz allows about one request per second unauthenticated, so this is a
background job: run it with a limit, let it fill `isrc_map`, then apply the
MBIDs to the Deezer tracks. For the full corpus a local MusicBrainz ISRC table
is the fast path; this is the bootstrap.
"""

from __future__ import annotations

import time

import httpx

from ..sources import corpus

API = "https://musicbrainz.org/ws/2/isrc/{isrc}?fmt=json"
UA = {"User-Agent": "spica-transitions/0.1 ( rafael@example.com )"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS isrc_map (
    isrc       TEXT PRIMARY KEY,
    mbid       TEXT,
    fetched_at INTEGER NOT NULL DEFAULT 0,
    note       TEXT NOT NULL DEFAULT ''
);
"""


def ensure(conn) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def resolve(limit: int = 2000, interval: float = 1.1) -> None:
    conn = corpus.connect()
    ensure(conn)
    rows = conn.execute(
        "SELECT DISTINCT isrc FROM playlist_tracks"
        " WHERE isrc IS NOT NULL AND isrc != ''"
        " AND isrc NOT IN (SELECT isrc FROM isrc_map)"
        " ORDER BY isrc LIMIT ?",
        (limit,),
    ).fetchall()
    print(f"isrcs to resolve: {len(rows):,}", flush=True)
    client = httpx.Client(headers=UA, timeout=30.0, follow_redirects=True)
    found = 0
    for i, row in enumerate(rows, 1):
        isrc = row[0]
        mbid = None
        note = ""
        try:
            response = client.get(API.format(isrc=isrc))
            if response.status_code in (429, 503):
                time.sleep(5)
                response = client.get(API.format(isrc=isrc))
            response.raise_for_status()
            data = response.json()
            recordings = data.get("recordings") or []
            if recordings:
                mbid = recordings[0].get("id")
                found += 1
            else:
                note = "no recording"
        except Exception as exc:
            note = str(exc)[:120]
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO isrc_map(isrc, mbid, fetched_at, note)"
                " VALUES (?,?,strftime('%s','now'),?)",
                (isrc, mbid, note),
            )
        if i % 50 == 0:
            print(f"  {i:,}/{len(rows):,}  found {found:,}", flush=True)
        time.sleep(interval)
    print(f"done: {found:,}/{len(rows):,} mapped", flush=True)


def apply() -> None:
    conn = corpus.connect()
    ensure(conn)
    with conn:
        conn.execute(
            "UPDATE playlist_tracks SET mbid = ("
            " SELECT isrc_map.mbid FROM isrc_map WHERE isrc_map.isrc = playlist_tracks.isrc"
            ") WHERE mbid IS NULL AND isrc IN (SELECT isrc FROM isrc_map WHERE mbid IS NOT NULL)"
        )
    row = conn.execute(
        "SELECT COUNT(*) FROM playlist_tracks WHERE mbid IS NOT NULL AND mbid != ''"
    ).fetchone()
    print(f"tracks with mbid: {row[0]:,}")
