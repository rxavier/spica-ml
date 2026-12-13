"""SQLite cache for Sveriges Radio P2 playlists, one row per song."""

import sqlite3

from data.common import config

SCHEMA = """
-- which station-days have been requested, so a re-run only asks for new ones
CREATE TABLE IF NOT EXISTS days (
    channel    TEXT NOT NULL,
    airdate    TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    PRIMARY KEY (channel, airdate)
);

-- One row per broadcast song. The API answers a request with a window that can
-- straddle midnight, so the key is the song's start, not the day asked for.
CREATE TABLE IF NOT EXISTS songs (
    channel    TEXT NOT NULL,
    starttime  INTEGER NOT NULL,
    title      TEXT NOT NULL,
    artist     TEXT,
    composer   TEXT,
    duration   INTEGER,
    fetched_at INTEGER NOT NULL,
    PRIMARY KEY (channel, starttime)
);
"""


def connect() -> sqlite3.Connection:
    config.SR_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.SR_DIR / "sr.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
