"""SQLite cache for WXYC flowsheet windows.

The API caps a request at eight days, so the cache is keyed by the window it was
fetched for; re-running only fetches windows that are missing.
"""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS windows (
    start_ms   INTEGER PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);

-- Compacted form: the raw windows are ~1.8 GB of flowsheet JSON; the plays are
-- a few hundred rows a day.
CREATE TABLE IF NOT EXISTS plays (
    airdate      TEXT NOT NULL,
    pid          TEXT NOT NULL,
    programme    TEXT,
    position     INTEGER NOT NULL,
    offset       INTEGER NOT NULL,
    duration     INTEGER,
    gap_next     INTEGER,
    artist       TEXT NOT NULL,
    title        TEXT NOT NULL,
    release_year INTEGER,
    station_tags TEXT,
    PRIMARY KEY (pid, position)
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
