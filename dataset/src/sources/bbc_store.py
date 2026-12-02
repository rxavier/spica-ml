"""SQLite cache for BBC schedule pages and programme segment tracklists.

Two tables, keyed by what the fetch addresses: a schedule page is per day, a
segments document is per programme. Both are cached verbatim so a re-run only
fetches what is missing.
"""

import sqlite3

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS schedules (
    airdate    TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS segments (
    pid        TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    config.BBC_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.BBC_DIR / "bbc.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
