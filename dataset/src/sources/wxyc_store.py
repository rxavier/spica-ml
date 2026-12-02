"""SQLite cache for WXYC flowsheet windows.

The API caps a request at eight days, so the cache is keyed by the window it was
fetched for; re-running only fetches windows that are missing.
"""

import sqlite3

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS windows (
    start_ms   INTEGER PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    config.WXYC_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.WXYC_DIR / "wxyc.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
