import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_pages (
    offset     INTEGER PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS plays (
    id            INTEGER PRIMARY KEY,
    airdate       TEXT,
    airdate_ts    REAL,
    show_id       INTEGER,
    song          TEXT,
    artist        TEXT,
    album         TEXT,
    recording_id  TEXT,
    release_id    TEXT,
    release_date  TEXT,
    artist_ids    TEXT,
    play_type     TEXT,
    is_music      INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS plays_show ON plays(show_id, airdate_ts);
CREATE INDEX IF NOT EXISTS plays_rec ON plays(recording_id);
CREATE INDEX IF NOT EXISTS plays_ts ON plays(airdate_ts);
"""


def connect() -> sqlite3.Connection:
    config.KEXP_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.KEXP_DB, timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
