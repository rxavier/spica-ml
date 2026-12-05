"""SQLite store for Deezer editorial playlists.

Kept apart from the KEXP index: this is the Deezer playlist store, not the KEXP station index. One
row per playlist order, one row per playlist track. Deezer tracks carry ISRCs
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from data.common import config

PATH = config.DEEZER_DB

SCHEMA = """
CREATE TABLE IF NOT EXISTS playlists (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT NOT NULL,
    source_id   TEXT NOT NULL,
    title       TEXT,
    creator     TEXT,
    url         TEXT,
    track_count INTEGER,
    same_artist REAL,
    meta        TEXT NOT NULL DEFAULT '{}',
    fetched_at  INTEGER NOT NULL DEFAULT 0,
    UNIQUE(source, source_id)
);
CREATE TABLE IF NOT EXISTS playlist_tracks (
    playlist_id     INTEGER NOT NULL,
    position        INTEGER NOT NULL,
    source_track_id TEXT,
    isrc            TEXT,
    mbid            TEXT,
    artist          TEXT,
    title           TEXT,
    album           TEXT,
    duration        INTEGER,
    PRIMARY KEY (playlist_id, position)
);
CREATE INDEX IF NOT EXISTS pt_mbid ON playlist_tracks(mbid);
CREATE INDEX IF NOT EXISTS pt_isrc ON playlist_tracks(isrc);
"""


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = Path(path or PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def has_playlist(conn, source: str, source_id: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM playlists WHERE source=? AND source_id=?", (source, source_id)
    ).fetchone()
    return row is not None


def save_playlist(
    conn,
    source: str,
    source_id: str,
    title: str | None,
    creator: str | None,
    url: str | None,
    tracks: list[dict],
    meta: dict | None = None,
) -> int:
    same_artist = 0.0
    artists = [t.get("artist") or "" for t in tracks]
    pairs = max(1, len(artists) - 1)
    same_artist = sum(1 for a, b in zip(artists, artists[1:]) if a and a == b) / pairs
    with conn:
        cur = conn.execute(
            "INSERT OR REPLACE INTO playlists(source, source_id, title, creator, url,"
            " track_count, same_artist, meta, fetched_at)"
            " VALUES (?,?,?,?,?,?,?,?,strftime('%s','now'))",
            (
                source,
                source_id,
                title,
                creator,
                url,
                len(tracks),
                same_artist,
                json.dumps(meta or {}, ensure_ascii=False),
            ),
        )
        pid = cur.lastrowid
        conn.execute("DELETE FROM playlist_tracks WHERE playlist_id=?", (pid,))
        conn.executemany(
            "INSERT INTO playlist_tracks(playlist_id, position, source_track_id, isrc,"
            " mbid, artist, title, album, duration) VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    pid,
                    i,
                    t.get("source_track_id"),
                    t.get("isrc"),
                    t.get("mbid"),
                    t.get("artist"),
                    t.get("title"),
                    t.get("album"),
                    t.get("duration"),
                )
                for i, t in enumerate(tracks)
            ],
        )
    return pid
