"""SQLite cache for NTS: shows, episodes, and their tracklists."""

from __future__ import annotations

import sqlite3

from data.common import config

DB = config.DATA / "nts" / "nts.sqlite"

SCHEMA = """
CREATE TABLE IF NOT EXISTS shows (
    show_alias TEXT PRIMARY KEY,
    name TEXT,
    episodes_fetched INTEGER NOT NULL DEFAULT 0,
    fetched_at INTEGER
);
CREATE TABLE IF NOT EXISTS episodes (
    episode_alias TEXT PRIMARY KEY,
    show_alias TEXT NOT NULL,
    broadcast TEXT,
    name TEXT,
    tracklist_fetched INTEGER NOT NULL DEFAULT 0,
    fetched_at INTEGER
);
CREATE TABLE IF NOT EXISTS tracklists (
    episode_alias TEXT NOT NULL,
    position INTEGER NOT NULL,
    artist TEXT,
    title TEXT,
    offset INTEGER,
    duration INTEGER,
    isrc TEXT,
    mb_track_id TEXT,
    PRIMARY KEY (episode_alias, position)
);
CREATE INDEX IF NOT EXISTS episodes_show ON episodes(show_alias);
"""


def connect() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, timeout=60)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    con.commit()
    return con
