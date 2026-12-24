"""SQLite cache for Echoes programme posts."""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS months (
    month      TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS posts (
    post_id    TEXT PRIMARY KEY,
    airdate    TEXT NOT NULL,
    programme  TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL
);
"""


def connect() -> sqlite3.Connection:
    config.ECHOES_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.ECHOES_DIR / "echoes.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
