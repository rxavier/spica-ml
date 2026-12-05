"""SQLite cache for BBC schedule pages and programme segment tracklists.

Two tables, keyed by what the fetch addresses: a schedule page is per day, a
segments document is per programme. Both are cached verbatim so a re-run only
fetches what is missing.
"""

import sqlite3

from data.common import config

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

-- Compacted form: the raw pages are ~6 GB of schedule HTML and segment JSON
-- whose only lasting value is the ordered tracklist.
CREATE TABLE IF NOT EXISTS programmes (
    pid        TEXT PRIMARY KEY,
    station    TEXT NOT NULL,
    airdate    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS plays (
    station     TEXT NOT NULL,
    airdate     TEXT NOT NULL,
    pid         TEXT NOT NULL,
    programme   TEXT,
    position    INTEGER NOT NULL,
    offset      INTEGER,
    duration    INTEGER,
    gap_next    INTEGER,
    artist      TEXT NOT NULL,
    title       TEXT NOT NULL,
    artist_mbid TEXT,
    PRIMARY KEY (pid, position)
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
