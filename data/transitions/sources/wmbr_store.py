"""SQLite cache for WMBR TrackBlaster index pages and playlists.

The index is 100 playlists per page and the site exposes no bulk export, so both
levels are cached verbatim: a re-run only fetches the pages and playlists that
are missing.
"""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS index_pages (
    page       INTEGER PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS playlists (
    id         TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);

-- Compacted form: the playlist pages are ~100 KB of HTML each whose only
-- lasting value is the ordered airplay log.
CREATE TABLE IF NOT EXISTS plays (
    playlist_id   TEXT NOT NULL,
    airdate       TEXT NOT NULL,
    programme     TEXT,
    position      INTEGER NOT NULL,
    offset        INTEGER,
    gap_next      INTEGER,
    artist        TEXT NOT NULL,
    title         TEXT NOT NULL,
    album         TEXT,
    release_year  INTEGER,
    misc          TEXT,
    PRIMARY KEY (playlist_id, position)
);
"""


def connect() -> sqlite3.Connection:
    config.WMBR_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.WMBR_DIR / "wmbr.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
