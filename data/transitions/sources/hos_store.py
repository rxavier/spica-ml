"""SQLite cache for Hearts of Space program JSON."""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS years (
    year       TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS programs (
    program_id TEXT PRIMARY KEY,
    airdate    TEXT,
    programme  TEXT,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    config.HOS_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.HOS_DIR / "hos.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
