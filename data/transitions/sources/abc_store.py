"""SQLite cache for ABC plays, one row per day."""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS days (
    airdate    TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);

-- Compacted form: the raw bodies are ~3 MB a day of nested JSON we mostly
-- discard, while the plays we keep are a few hundred rows.
CREATE TABLE IF NOT EXISTS plays (
    airdate      TEXT NOT NULL,
    position     INTEGER NOT NULL,
    offset       INTEGER NOT NULL,
    artist       TEXT NOT NULL,
    title        TEXT NOT NULL,
    duration     INTEGER,
    release_year INTEGER,
    PRIMARY KEY (airdate, position)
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
