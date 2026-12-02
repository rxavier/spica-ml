"""Resolve missing MBIDs in the assembled tracks from the MB recording index."""

from __future__ import annotations

import duckdb

import config

OUT = config.DATASET / "tracks_resolved.parquet"


def run():
    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'")
    con.execute("SET threads=2")
    con.execute(f"SET temp_directory='{config.MB_DIR / 'tmp'}'")
    con.execute(f"""
    CREATE TABLE lookup AS
    SELECT akey, tkey, min(mbid) AS mbid
    FROM read_parquet('{config.MB_DIR / "recordings.parquet"}')
    GROUP BY akey, tkey
    """)
    print("lookup", con.execute("SELECT count(*) FROM lookup").fetchone()[0], flush=True)
    con.execute(f"""
    COPY (
      SELECT t.* EXCLUDE (mbid),
             CASE WHEN t.mbid IS NULL OR t.mbid='' THEN l.mbid ELSE t.mbid END AS mbid
      FROM read_parquet('{config.DATASET / "tracks.parquet"}') t
      LEFT JOIN lookup l
        ON l.akey = lower(regexp_replace(t.artist, '[^a-z0-9]+', ' ', 'g'))
       AND l.tkey = lower(regexp_replace(t.title, '[^a-z0-9]+', ' ', 'g'))
    ) TO '{OUT}' (FORMAT PARQUET)
    """)
    print("wrote", OUT, flush=True)
    print(
        con.execute(f"SELECT count(*) n, count(mbid) mbid FROM read_parquet('{OUT}')").fetchone(),
        flush=True,
    )
    print(
        con.execute(f"""SELECT source, count(*) n, count(mbid) mbid
      FROM read_parquet('{OUT}') GROUP BY source ORDER BY source""").fetchall(),
        flush=True,
    )


if __name__ == "__main__":
    run()
