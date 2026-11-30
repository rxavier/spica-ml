"""MusicBrainz DJ-mix / compilation tracklists.

A release with a DJ-mix (or cross-artist compilation) secondary type is a
curated, ordered, cross-artist sequence with recording MBIDs. That is exactly a
transition source, and it needs no ISRC resolution: the tracks are already MBIDs
that join AcousticBrainz.

Tables needed from the core dump: release, release_group,
release_group_secondary_type_join, release_group_secondary_type, medium, track,
recording, release_status, artist_credit.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import duckdb
import polars as pl

from .. import config
from ..sources import corpus

MB_DIR = config.ROOT / "data" / "mb"
DUMP = MB_DIR / "mbdump"
SIMPLE = MB_DIR / "simple"
NULLSTR = r"\N"

# 1-based field positions in the PostgreSQL COPY text files.
FIELDS = {
    "release": [1, 2, 3, 4, 5, 6],          # id,gid,name,artist_credit,release_group,status
    "release_group": [1, 2, 3, 4, 5],        # id,gid,name,artist_credit,type
    "release_group_secondary_type_join": [1, 2],
    "release_group_secondary_type": [1, 2],
    "medium": [1, 2, 3],                     # id,release,position
    "track": [1, 2, 3, 4, 5, 6, 7, 8, 9],    # id,gid,recording,medium,position,number,name,artist_credit,length
    "recording": [1, 2, 3, 4, 5],            # id,gid,name,artist_credit,length
    "release_status": [1, 2],
    "artist_credit": [1, 2],
}

SCHEMAS = {
    "release": {"id": "BIGINT", "gid": "VARCHAR", "name": "VARCHAR",
                "artist_credit": "BIGINT", "release_group": "BIGINT", "status": "BIGINT"},
    "release_group": {"id": "BIGINT", "gid": "VARCHAR", "name": "VARCHAR",
                      "artist_credit": "BIGINT", "type": "BIGINT"},
    "release_group_secondary_type_join": {"release_group": "BIGINT", "secondary_type": "BIGINT"},
    "release_group_secondary_type": {"id": "BIGINT", "name": "VARCHAR"},
    "medium": {"id": "BIGINT", "release": "BIGINT", "position": "BIGINT"},
    "track": {"id": "BIGINT", "gid": "VARCHAR", "recording": "BIGINT",
              "medium": "BIGINT", "position": "BIGINT", "number": "VARCHAR",
              "name": "VARCHAR", "artist_credit": "BIGINT", "length": "BIGINT"},
    "recording": {"id": "BIGINT", "gid": "VARCHAR", "name": "VARCHAR",
                  "artist_credit": "BIGINT", "length": "BIGINT"},
    "release_status": {"id": "BIGINT", "name": "VARCHAR"},
    "artist_credit": {"id": "BIGINT", "name": "VARCHAR"},
}


def simplify() -> None:
    SIMPLE.mkdir(parents=True, exist_ok=True)
    for table, fields in FIELDS.items():
        src = DUMP / table
        dst = SIMPLE / f"{table}.tsv"
        if not src.exists():
            raise FileNotFoundError(src)
        if dst.exists() and dst.stat().st_size > 0:
            continue
        print(f"cut {table} ...", flush=True)
        with dst.open("wb") as fh:
            subprocess.run(
                ["cut", "-f" + ",".join(str(x) for x in fields), str(src)],
                stdout=fh,
                check=True,
            )


def build() -> None:
    simplify()
    con = duckdb.connect()
    (MB_DIR / "tmp").mkdir(parents=True, exist_ok=True)
    con.execute("SET memory_limit='8GB'")
    con.execute(f"SET temp_directory='{MB_DIR / 'tmp'}'")
    large = {"track", "recording", "medium"}
    for table, schema in SCHEMAS.items():
        cols = ", ".join(f"'{k}': '{v}'" for k, v in schema.items())
        kind = "VIEW" if table in large else "TABLE"
        con.execute(
            f"CREATE {kind} {table} AS SELECT * FROM read_csv("
            f"'{SIMPLE / (table + '.tsv')}', delim='\\t', header=false, quote='', "
            f"escape='', nullstr='{NULLSTR}', columns={{{cols}}})"
        )
        print(f"loaded {table}: {con.execute(f'SELECT count(*) FROM {table}').fetchone()[0]:,}", flush=True)

    con.execute("""
    CREATE TABLE seq_types AS
    SELECT DISTINCT j.release_group, lower(t.name) AS type
    FROM release_group_secondary_type_join j
    JOIN release_group_secondary_type t ON t.id = j.secondary_type
    WHERE lower(t.name) IN ('dj-mix', 'mixtape/street', 'compilation');

    CREATE TABLE rows AS
    SELECT r.gid AS release_gid, r.name AS release_name, ac.name AS release_artist,
           st.type AS type, m.position AS medium_pos, tr.position AS track_pos,
           rec.gid AS mbid, rec.name AS title, ac2.name AS artist, rec.length AS length
    FROM release r
    JOIN release_status rs ON rs.id = r.status AND rs.name = 'Official'
    JOIN seq_types st ON st.release_group = r.release_group
    JOIN medium m ON m.release = r.id
    JOIN track tr ON tr.medium = m.id
    JOIN recording rec ON rec.id = tr.recording
    JOIN artist_credit ac ON ac.id = r.artist_credit
    JOIN artist_credit ac2 ON ac2.id = rec.artist_credit
    WHERE rec.gid IS NOT NULL;

    CREATE TABLE rows2 AS
    SELECT *, lag(artist) OVER (PARTITION BY release_gid ORDER BY medium_pos, track_pos) AS prev_artist
    FROM rows;

    CREATE TABLE stats AS
    SELECT * FROM (
      SELECT release_gid, release_name, release_artist, type,
             count(*) AS n,
             count(DISTINCT artist) AS artists,
             avg(CASE WHEN artist = prev_artist THEN 1.0 ELSE 0.0 END) AS same_artist
      FROM rows2
      GROUP BY release_gid, release_name, release_artist, type
    ) WHERE n BETWEEN 5 AND 100 AND artists >= 2 AND same_artist <= 0.2;
    """)
    con.execute("""
    COPY (SELECT r.* FROM rows r JOIN stats s USING (release_gid)
            ORDER BY r.release_gid, r.medium_pos, r.track_pos)
    TO 'data/mb/mb_tracks.parquet' (FORMAT PARQUET);
    COPY (SELECT * FROM stats ORDER BY type, release_name)
    TO 'data/mb/mb_playlists.parquet' (FORMAT PARQUET);
    """)
    print(con.execute("SELECT type, count(*) FROM stats GROUP BY type ORDER BY type").fetchall())


def ingest(limit: int | None = None, types: tuple[str, ...] | None = None) -> None:
    playlists = pl.read_parquet(MB_DIR / "mb_playlists.parquet")
    tracks = pl.read_parquet(MB_DIR / "mb_tracks.parquet")
    if types:
        playlists = playlists.filter(pl.col("type").is_in(list(types)))
    if limit:
        playlists = playlists.head(limit)
    wanted = playlists["release_gid"].to_list()
    tracks = tracks.filter(pl.col("release_gid").is_in(wanted))
    grouped = {}
    for row in tracks.iter_rows(named=True):
        grouped.setdefault(row["release_gid"], []).append(row)
    conn = corpus.connect()
    saved = 0
    for row in playlists.iter_rows(named=True):
        items = grouped.get(row["release_gid"]) or []
        tracks_out = [
            {
                "source_track_id": None,
                "isrc": None,
                "mbid": t["mbid"],
                "artist": t["artist"],
                "title": t["title"],
                "album": "",
                "duration": round(t["length"] / 1000) if t["length"] else None,
            }
            for t in items
        ]
        corpus.save_playlist(
            conn, "mb", row["release_gid"], row["release_name"], row["release_artist"],
            f"https://musicbrainz.org/release/{row['release_gid']}", tracks_out,
            {"type": row["type"]},
        )
        saved += 1
        if saved % 500 == 0:
            print(f"  saved {saved}", flush=True)
    print(f"done: saved {saved}", flush=True)
