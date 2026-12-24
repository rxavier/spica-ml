"""SQLite cache for Confessor daily playlists (WPFW, WSLR), one row per day."""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS days (
    station    TEXT NOT NULL,
    airdate    TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL,
    PRIMARY KEY (station, airdate)
);
"""


def connect() -> sqlite3.Connection:
    config.CONFESSOR_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.CONFESSOR_DIR / "confessor.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
