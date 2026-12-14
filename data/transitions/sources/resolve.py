"""Resolve a source's plays to MusicBrainz recordings, at build time.

Every source build ends with `resolve(path)`: it takes the distinct
`(artist, title, isrc)` keys of that source's plays, resolves them against the
MusicBrainz recording index in sequential passes — ISRC, then exact pair, then
title with its bracketed suffixes stripped, then the first credited artist, then
the artist before ` & ` — writes `mbid` back into the source parquet, and then
`fetch_ab(path)` pulls AcousticBrainz for the MBIDs the cache has never seen.

Doing it here, rather than in a stage after the merge, means resolution and the
AB fetch cannot drift apart: whatever this build resolved is what gets fetched,
in the same run. It also runs over distinct keys (a few hundred thousand)
instead of every play (millions).

The passes are separate UPDATE statements on purpose. Five joins in one
statement against the full 31M-row lookup is what made `resolve_mbids` need
gigabytes and fail at a large DuckDB budget; each pass here touches a smaller
remainder.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import duckdb

from data.common import config

NORMAL = "regexp_replace(lower(trim({col})), '[^a-z0-9]+', ' ', 'g')"
STRIP = (
    "regexp_replace(lower(trim(regexp_replace({col}, "
    "'\\([^)]*\\)|\\[[^]]*\\]', ' ', 'g'))), '[^a-z0-9]+', ' ', 'g')"
)


def _keys_sql(table: str) -> str:
    return f"""
    SELECT DISTINCT
      {NORMAL.format(col="artist")} AS a0,
      {NORMAL.format(col="title")}  AS t0,
      {STRIP.format(col="title")}   AS t1,
      {NORMAL.format(col="split_part(artist, ',', 1)")} AS a1,
      {NORMAL.format(col="split_part(artist, ' & ', 1)")} AS a2
    FROM {table}
    """


def connect(memory_limit: str, threads: int) -> duckdb.DuckDBPyConnection:
    config.TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")
    con.execute(f"SET temp_directory='{config.TMP / 'duckdb_resolve'}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def resolve(path, memory_limit: str = "3GB", threads: int = 2) -> dict:
    """Add a resolved `mbid` column to a source parquet, in place."""
    con = connect(memory_limit, threads)
    con.execute(f"CREATE TEMP TABLE src AS SELECT * FROM read_parquet('{path}')")
    rows = con.execute("SELECT count(*) FROM src").fetchone()[0]
    cols = {r[0] for r in con.execute("DESCRIBE src").fetchall()}
    isrc = "upper(isrc)" if "isrc" in cols else "NULL::VARCHAR"
    con.execute(
        f"""CREATE TEMP TABLE keys AS
            SELECT DISTINCT
              {NORMAL.format(col="artist")} AS a0,
              {NORMAL.format(col="title")}  AS t0,
              {STRIP.format(col="title")}   AS t1,
              {NORMAL.format(col="split_part(artist, ',', 1)")} AS a1,
              {NORMAL.format(col="split_part(artist, ' & ', 1)")} AS a2,
              {isrc} AS isrc
            FROM src"""
    )
    con.execute("ALTER TABLE keys ADD COLUMN mbid VARCHAR")
    nkeys = con.execute("SELECT count(*) FROM keys").fetchone()[0]

    con.execute(
        f"""CREATE TEMP TABLE isrcmap AS
            SELECT upper(isrc) AS isrc, min(mbid) AS mbid
            FROM read_parquet('{config.MB_DIR / "isrc_map.parquet"}')
            WHERE isrc IS NOT NULL GROUP BY 1"""
    )
    con.execute(
        f"""CREATE TEMP TABLE lookup AS
            SELECT akey, tkey, min(mbid) AS mbid
            FROM read_parquet('{config.MB_DIR / "recordings.parquet"}')
            GROUP BY 1, 2"""
    )

    con.execute(
        """UPDATE keys SET mbid = i.mbid FROM isrcmap i
           WHERE keys.mbid IS NULL AND keys.isrc = i.isrc"""
    )
    pass_names = []

    def run_pass(name: str, cond: str) -> None:
        before = con.execute("SELECT count(*) FROM keys WHERE mbid IS NOT NULL").fetchone()[0]
        con.execute(
            f"UPDATE keys SET mbid = l.mbid FROM lookup l WHERE keys.mbid IS NULL AND {cond}"
        )
        after = con.execute("SELECT count(*) FROM keys WHERE mbid IS NOT NULL").fetchone()[0]
        pass_names.append((name, after - before))

    run_pass("exact", "l.akey = keys.a0 AND l.tkey = keys.t0")
    run_pass("title_stripped", "l.akey = keys.a0 AND l.tkey = keys.t1")
    run_pass("first_artist", "l.akey = keys.a1 AND l.tkey = keys.t1")
    run_pass("amp_artist", "l.akey = keys.a2 AND l.tkey = keys.t0")

    con.execute(
        """CREATE TEMP TABLE keymap AS
           SELECT a0, t0, t1, a1, a2, min(mbid) AS mbid FROM keys
           WHERE mbid IS NOT NULL GROUP BY 1, 2, 3, 4, 5"""
    )
    con.execute(
        f"""CREATE TEMP TABLE src2 AS
            SELECT src.*,
              {NORMAL.format(col="artist")} AS a0,
              {NORMAL.format(col="title")}  AS t0,
              {STRIP.format(col="title")}   AS t1,
              {NORMAL.format(col="split_part(artist, ',', 1)")} AS a1,
              {NORMAL.format(col="split_part(artist, ' & ', 1)")} AS a2
            FROM src"""
    )
    # A source that already carries MBIDs (KEXP gets recording_id from its API)
    # must keep them: those are authoritative, our key matching is a fallback.
    keep = "coalesce(s.mbid, k.mbid)" if "mbid" in cols else "k.mbid"
    tmp = f"{path}.resolved"
    con.execute(
        f"""COPY (
              SELECT s.* EXCLUDE (a0, t0, t1, a1, a2), {keep} AS mbid
              FROM src2 s LEFT JOIN keymap k USING (a0, t0, t1, a1, a2)
            ) TO '{tmp}' (FORMAT PARQUET)"""
    )
    con.close()
    Path(tmp).replace(path)

    stats = {"rows": rows, "keys": nkeys, "passes": pass_names}
    return stats


def fetch_ab(path, concurrency: int = 8) -> int:
    """Fetch AcousticBrainz for the MBIDs in this source that we do not have."""
    import polars as pl

    from data.common.ab import ab_lowlevel

    mbids = sorted({m for m in pl.read_parquet(path, columns=["mbid"])["mbid"].to_list() if m})
    asyncio.run(ab_lowlevel.fetch(mbids, concurrency))
    return len(mbids)


def finalize(path, memory_limit: str = "3GB", threads: int = 2, concurrency: int = 8) -> dict:
    """Resolve a freshly built source parquet and fetch its AB delta.

    Called at the end of every source's build(), so the `mbid` column and the
    AcousticBrainz payloads are always in step with the plays just written.
    """
    stats = resolve(path, memory_limit, threads)
    fetch_ab(path, concurrency)
    print(
        f"resolved {path}: {stats['rows']:,} rows, {stats['keys']:,} keys, "
        f"passes {stats['passes']}",
        flush=True,
    )
    return stats


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Resolve a source parquet to MBIDs.")
    ap.add_argument("--plays", required=True, help="source plays.parquet to rewrite")
    ap.add_argument("--memory-limit", default="3GB")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--fetch-ab", action="store_true", help="fetch AB for the MBIDs")
    ap.add_argument("--ab-concurrency", type=int, default=8)
    args = ap.parse_args()

    stats = resolve(args.plays, args.memory_limit, args.threads)
    print(
        f"{args.plays}: {stats['rows']:,} rows, {stats['keys']:,} keys, passes {stats['passes']}",
        flush=True,
    )
    if args.fetch_ab:
        n = fetch_ab(args.plays, args.ab_concurrency)
        print(f"ab fetch requested for {n:,} mbids", flush=True)


if __name__ == "__main__":
    main()
