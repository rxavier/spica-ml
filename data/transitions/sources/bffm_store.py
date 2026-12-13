"""SQLite cache for bff.fm broadcast pages, one row per broadcast id."""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS broadcasts (
    id         INTEGER PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    config.BFFM_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.BFFM_DIR / "bffm.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
