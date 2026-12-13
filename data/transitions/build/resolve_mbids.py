"""Resolve missing MBIDs in the assembled tracks from the MB recording index."""

from __future__ import annotations

import duckdb

from data.common import config

OUT = config.DATASET / "tracks_resolved.parquet"


def run():
    config.TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='10GB'")
    con.execute("SET threads=2")
    con.execute(f"SET temp_directory='{config.TMP / 'duckdb_resolve'}'")
    con.execute(f"""
    CREATE TABLE lookup AS
    SELECT akey, tkey, min(mbid) AS mbid
    FROM read_parquet('{config.MB_DIR / "recordings.parquet"}')
    GROUP BY akey, tkey
    """)
    print("lookup", con.execute("SELECT count(*) FROM lookup").fetchone()[0], flush=True)
    # ISRC is an exact identifier when the source carries one (NTS tracklists do),
    # so it is tried before the fuzzy title/artist match.
    con.execute(f"""
    CREATE TABLE isrc_lookup AS
    SELECT isrc, min(mbid) AS mbid
    FROM read_parquet('{config.MB_DIR / "isrc_map.parquet"}')
    GROUP BY isrc
    """)
    print("isrc", con.execute("SELECT count(*) FROM isrc_lookup").fetchone()[0], flush=True)
    con.execute(f"""
    COPY (
      SELECT t.* EXCLUDE (mbid),
             CASE WHEN t.mbid IS NOT NULL AND t.mbid <> '' THEN t.mbid
                  WHEN i.mbid IS NOT NULL THEN i.mbid
                  ELSE l.mbid END AS mbid
      FROM read_parquet('{config.DATASET / "tracks.parquet"}') t
      LEFT JOIN isrc_lookup i ON i.isrc = upper(t.isrc)
      LEFT JOIN lookup l
        ON l.akey = regexp_replace(lower(t.artist), '[^a-z0-9]+', ' ', 'g')
       AND l.tkey = regexp_replace(lower(t.title), '[^a-z0-9]+', ' ', 'g')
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
