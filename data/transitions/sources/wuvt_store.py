"""SQLite cache for WUVT playlists: date pages + parsed sets/plays."""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS days (
    date_key   TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sets (
    set_id     TEXT PRIMARY KEY,
    date_key   TEXT,
    airdate    TEXT,
    programme  TEXT,
    dj         TEXT,
    rows       INTEGER NOT NULL,
    fetched_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS plays (
    set_id    TEXT NOT NULL,
    position  INTEGER NOT NULL,
    airdate   TEXT,
    programme TEXT,
    dj        TEXT,
    offset    INTEGER NOT NULL,
    gap_next  INTEGER,
    artist    TEXT NOT NULL,
    title     TEXT NOT NULL,
    album     TEXT,
    PRIMARY KEY (set_id, position)
);
"""


def connect() -> sqlite3.Connection:
    config.WUVT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.WUVT_DIR / "wuvt.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
