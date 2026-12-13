"""SQLite cache for WFMU program/year indexes and the parsed airplay log.

Show pages are ~330 KB each and the archive is a few hundred thousand shows, so
they are parsed at fetch time and only the rows are kept: caching the HTML would
be ~90 GB for no gain, since a parse bug is fixed by re-crawling one program.
"""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS aliases (
    alias      TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);

-- one row per (program, year) listing page, which enumerates its show ids
CREATE TABLE IF NOT EXISTS program_years (
    alias      TEXT NOT NULL,
    year       TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL,
    PRIMARY KEY (alias, year)
);

-- completion marker: which show ids have already been parsed
CREATE TABLE IF NOT EXISTS shows (
    show_id    TEXT PRIMARY KEY,
    alias      TEXT,
    airdate    TEXT,
    rows       INTEGER NOT NULL,
    fetched_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS plays (
    show_id      TEXT NOT NULL,
    position     INTEGER NOT NULL,
    airdate      TEXT NOT NULL,
    programme    TEXT,
    offset       INTEGER,
    gap_next     INTEGER,
    artist       TEXT NOT NULL,
    title        TEXT NOT NULL,
    album        TEXT,
    release_year INTEGER,
    comments     TEXT,
    PRIMARY KEY (show_id, position)
);
"""


def connect() -> sqlite3.Connection:
    config.WFMU_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.WFMU_DIR / "wfmu.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
