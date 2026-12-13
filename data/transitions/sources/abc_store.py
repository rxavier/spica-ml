"""SQLite cache for ABC plays: one row per station-day.

The API is per-station (`station=triplej|doublej|jazz|country|classic`), so the
key is (station, airdate). Older caches keyed by airdate alone are migrated in
place: their rows are Triple J by construction.
"""

import sqlite3

from data.common import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS days (
    station    TEXT NOT NULL,
    airdate    TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    body       TEXT NOT NULL,
    PRIMARY KEY (station, airdate)
);

-- Compacted form: the raw bodies are ~3 MB a day of nested JSON we mostly
-- discard, while the plays we keep are a few hundred rows.
CREATE TABLE IF NOT EXISTS plays (
    station      TEXT NOT NULL,
    airdate      TEXT NOT NULL,
    position     INTEGER NOT NULL,
    offset       INTEGER NOT NULL,
    artist       TEXT NOT NULL,
    title        TEXT NOT NULL,
    duration     INTEGER,
    release_year INTEGER,
    PRIMARY KEY (station, airdate, position)
);
"""


def _migrate(conn: sqlite3.Connection) -> None:
    """Old cache: days(airdate PK) / plays(airdate, position PK)."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(days)")}
    if cols and "station" not in cols:
        with conn:
            conn.execute("ALTER TABLE days RENAME TO days_old")
            conn.execute("ALTER TABLE plays RENAME TO plays_old")
            conn.executescript(SCHEMA)
            conn.execute(
                "INSERT INTO days SELECT 'triplej', airdate, fetched_at, body FROM days_old"
            )
            conn.execute(
                "INSERT INTO plays SELECT 'triplej', airdate, position, offset, artist, "
                "title, duration, release_year FROM plays_old"
            )
            conn.execute("DROP TABLE days_old")
            conn.execute("DROP TABLE plays_old")
        print("abc store migrated to (station, airdate)", flush=True)


def connect() -> sqlite3.Connection:
    config.ABC_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.ABC_DIR / "abc.sqlite", timeout=60)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    _migrate(conn)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn
