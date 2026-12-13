"""SQLite cache for Spinitron calendar feeds and playlist pages.

Two levels, both cached verbatim: the `calendar-feed` JSON that enumerates a
station's airings, and the server-rendered playlist page that carries the spins.
A re-run only fetches what is missing.
"""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS feeds (
    station      TEXT NOT NULL,
    window_start TEXT NOT NULL,
    fetched_at   INTEGER NOT NULL,
    body         TEXT NOT NULL,
    PRIMARY KEY (station, window_start)
);

CREATE TABLE IF NOT EXISTS playlists (
    station    TEXT NOT NULL,
    pl_id      INTEGER NOT NULL,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL,
    PRIMARY KEY (station, pl_id)
);

-- Compacted form: a playlist page is ~70 KB of HTML whose only lasting value is
-- the ordered airplay log.
CREATE TABLE IF NOT EXISTS plays (
    station   TEXT NOT NULL,
    pl_id     INTEGER NOT NULL,
    airdate   TEXT NOT NULL,
    programme TEXT,
    category  TEXT,
    position  INTEGER NOT NULL,
    offset    INTEGER,
    gap_next  INTEGER,
    artist    TEXT NOT NULL,
    title     TEXT NOT NULL,
    album     TEXT,
    PRIMARY KEY (station, pl_id, position)
);
"""


def connect() -> sqlite3.Connection:
    config.SPINITRON_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.SPINITRON_DIR / "spinitron.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
