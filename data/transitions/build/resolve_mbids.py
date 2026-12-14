"""Resolve missing MBIDs in the assembled tracks from the MB recording index."""

from __future__ import annotations

import duckdb

from data.common import config

OUT = config.DATASET / "tracks_resolved.parquet"


def run(memory_limit: str = "10GB", threads: int = 2):
    """Resolve against the MB recording index.

    The lookup is 31M (artist, title) keys, so the budget is a real knob: on a
    small machine pass something like `--memory-limit 3GB` and let DuckDB spill
    to `temp_directory` instead of holding the hash table.
    """
    config.TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")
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
    # Fallback chain, in order of how safe the match is: the exact pair, then
    # the title with its bracketed suffixes removed ("(...)", "[...]"), then the
    # first credited artist plus that stripped title, then the artist before an
    # ampersand. Measured on the unresolved plays, the pair alone matches 0.4%
    # and the chain reaches 8.5%.
    plain_a = "regexp_replace(lower(trim(t.artist)), '[^a-z0-9]+', ' ', 'g')"
    plain_t = "regexp_replace(lower(trim(t.title)), '[^a-z0-9]+', ' ', 'g')"
    strip_t = (
        "regexp_replace(lower(trim(regexp_replace(t.title, "
        "'\\([^)]*\\)|\\[[^]]*\\]', ' ', 'g'))), '[^a-z0-9]+', ' ', 'g')"
    )
    first_a = "regexp_replace(lower(trim(split_part(t.artist, ',', 1))), '[^a-z0-9]+', ' ', 'g')"
    amp_a = "regexp_replace(lower(trim(split_part(t.artist, ' & ', 1))), '[^a-z0-9]+', ' ', 'g')"
    con.execute(f"""
    COPY (
      SELECT t.* EXCLUDE (mbid),
             coalesce(NULLIF(t.mbid, ''), i.mbid, l0.mbid, l1.mbid, l2.mbid, l3.mbid) AS mbid
      FROM read_parquet('{config.DATASET / "tracks.parquet"}') t
      LEFT JOIN isrc_lookup i ON i.isrc = upper(t.isrc)
      LEFT JOIN lookup l0 ON l0.akey = {plain_a} AND l0.tkey = {plain_t}
      LEFT JOIN lookup l1 ON l1.akey = {plain_a} AND l1.tkey = {strip_t}
      LEFT JOIN lookup l2 ON l2.akey = {first_a} AND l2.tkey = {strip_t}
      LEFT JOIN lookup l3 ON l3.akey = {amp_a} AND l3.tkey = {plain_t}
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


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Resolve MBIDs from the MB index.")
    ap.add_argument("--memory-limit", default="10GB")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    run(args.memory_limit, args.threads)


if __name__ == "__main__":
    main()
