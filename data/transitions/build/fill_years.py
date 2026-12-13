"""Prefer the MusicBrainz earliest-official year, keep a source year as fallback.

The old version dropped the column and replaced it with MB's, which threw away a
station-reported release year whenever MB had none. Now MB wins where it exists
and the source value survives otherwise, so "unknown" means both are missing.

Streamed through DuckDB: the catalogue is ~7M rows and this is a left join
against a two-column year lookup, previously done eagerly in polars. The join is
ordered by `id` on the way out, so the catalogue has a stable layout.
"""

from __future__ import annotations

import duckdb
import polars as pl

from data.common import config

YEARS = config.MB_DIR / "recording_years.parquet"


def _years_join(con, src, sort_key, out):
    """Rewrite `src` with MB years where they exist, keeping its column order.

    The MB year table has 32M recordings and the catalogue a few million, so the
    lookup side is cut down to the MBIDs actually wanted first: a straight left
    join puts 32M rows through the hash table and does not fit a small budget.
    """
    con.execute(
        f"""
        COPY (
          WITH want AS (SELECT DISTINCT mbid FROM read_parquet('{src}'))
          SELECT t.* REPLACE (coalesce(CAST(y.year AS INTEGER), t.year) AS year)
          FROM read_parquet('{src}') t
          LEFT JOIN (
            SELECT mbid, year FROM read_parquet('{YEARS}') SEMI JOIN want USING (mbid)
          ) y USING (mbid)
          ORDER BY t.{sort_key}
        ) TO '{out}' (FORMAT PARQUET)
        """
    )


def run():
    config.TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    con.execute("SET threads=2")
    con.execute(f"SET temp_directory='{config.TMP / 'duckdb_years'}'")

    src = config.DATASET / "tracks.parquet"
    tmp = config.DATASET / "tracks.years.tmp.parquet"
    _years_join(con, src, "id", tmp)
    tmp.replace(src)

    counts = con.execute(f"SELECT count(year), count(*) FROM read_parquet('{src}')").fetchone()
    print("filled", counts[0], "/", counts[1], flush=True)

    # sync feature-track metadata if present; normally absent, since this runs
    # before build_features. The tracks table is the source of truth: a feature
    # row takes its year from there, exactly as build_features would have joined it.
    fp = config.FEATURES / "tracks.parquet"
    if fp.exists():
        ftmp = config.FEATURES / "tracks.years.tmp.parquet"
        con.execute(
            f"""
            COPY (
              SELECT f.* REPLACE (t.year AS year)
              FROM read_parquet('{fp}') f
              LEFT JOIN (SELECT id, year FROM read_parquet('{src}')) t USING (id)
              ORDER BY f.id
            ) TO '{ftmp}' (FORMAT PARQUET)
            """
        )
        ftmp.replace(fp)
        print("feature tracks", pl.scan_parquet(fp).select(pl.len()).collect().item(), flush=True)
    con.close()


if __name__ == "__main__":
    run()
