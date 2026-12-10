"""SQLite cache for NPR Cadence station playlists, one row per station-day."""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS days (
    channel    TEXT NOT NULL,
    airdate    TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL,
    PRIMARY KEY (channel, airdate)
);

-- Compacted form: the day payloads are nested episode/song objects; what
-- survives is the ordered airplay log.
CREATE TABLE IF NOT EXISTS plays (
    channel     TEXT NOT NULL,
    airdate     TEXT NOT NULL,
    episode_id  TEXT NOT NULL,
    programme   TEXT,
    position    INTEGER NOT NULL,
    offset      INTEGER,
    duration    INTEGER,
    gap_next    INTEGER,
    artist      TEXT NOT NULL,
    title       TEXT NOT NULL,
    album       TEXT,
    release_year INTEGER,
    PRIMARY KEY (episode_id, position)
);
"""


def connect() -> sqlite3.Connection:
    config.CADENCE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.CADENCE_DIR / "cadence.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
