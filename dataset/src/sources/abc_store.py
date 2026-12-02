"""SQLite cache for ABC plays, one row per day."""

import sqlite3

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS days (
    airdate    TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    config.ABC_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.ABC_DIR / "abc.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
