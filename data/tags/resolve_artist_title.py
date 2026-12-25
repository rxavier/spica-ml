"""Resolve AcousticBrainz-feature recordings to embeat labels by artist/title.

Companion to the ISRC join in ``build_spotify.py``.  It targets the AB
recordings that have both feature blocks (``lowlevel_numeric`` and
``lowlevel_vectors``) and resolves them against embeat's exact normalised
``(artist_name, track_name)`` key, using the same normalisation as
``data.transitions.sources.resolve``.

Policy, from the leave-ISRC-out check on the existing tag table:

- empty/punctuation-only keys are dropped;
- keys that map to exactly one MusicBrainz recording are accepted, picking one
  finite embeat ISRC by popularity (ties by ISRC) -> ``artist_title_unique``;
- keys shared by multiple MB recordings are accepted only when an embeat row's
  ``release_year`` equals the recording's MusicBrainz year ->
  ``artist_title_year``;
- no stripped-title / first-artist passes: they added <1% in the check with
  lower precision, so exact keys only.

Output parquet columns:
    mbid, isrc, match_method, key_mbid_count, popularity, mb_year, embeat_year

The output is meant to sit beside the ISRC match table (or to be passed with
``--exclude`` set to the existing tag table for an incremental run).
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from data.common import config
from data.tags.build_spotify import TARGETS

NORMAL = "regexp_replace(lower(trim({col})), '[^a-z0-9]+', ' ', 'g')"
YEAR_MIN = 1900
YEAR_MAX = 2026


def _embeat_glob(value: str) -> str:
    path = Path(value).expanduser()
    if path.is_file():
        return str(path)
    for directory in (path, path / "data"):
        if directory.is_dir() and any(directory.glob("*.parquet")):
            return str(directory / "*.parquet")
    if "*" in value:
        return str(path)
    raise FileNotFoundError(f"no embeat parquet shards under {path}")


def _write_exclude(value: str, out: Path) -> Path:
    path = Path(value).expanduser()
    if path.suffix == ".npz":
        d = np.load(path, allow_pickle=False)
        if "mbid" not in d.files:
            raise ValueError(f"{path} has no mbid array")
        pl.DataFrame({"mbid": [str(m) for m in d["mbid"]]}).write_parquet(out)
    else:
        con = duckdb.connect()
        con.execute(
            f"""COPY (
                SELECT DISTINCT CAST(mbid AS VARCHAR) AS mbid
                FROM read_parquet('{path}')
            ) TO '{out}' (FORMAT PARQUET)"""
        )
        con.close()
    return out


def _connect(args, duck_dir: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET threads={args.threads}")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET temp_directory='{duck_dir}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def run(args) -> None:
    t0 = time.time()

    def log(label: str, value=None) -> None:
        if value is None:
            print(f"[{time.time() - t0:6.0f}s] {label}", flush=True)
        else:
            print(f"[{time.time() - t0:6.0f}s] {label}: {value}", flush=True)

    ab_dir = Path(args.ab).expanduser()
    mb_dir = Path(args.mb_dir).expanduser()
    embeat = _embeat_glob(args.embeat)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(args.temp_dir).expanduser()
    work = temp_dir / "work"
    if work.exists():
        shutil.rmtree(work)
    duck = work / "duck"
    duck.mkdir(parents=True)

    try:
        # ------------------------------------------------------------ targets + keys
        con = _connect(args, duck)
        con.execute(
            f"""CREATE TABLE ab AS
            SELECT DISTINCT mbid FROM read_parquet('{ab_dir / "lowlevel_numeric.parquet"}')
            SEMI JOIN (
              SELECT DISTINCT mbid FROM read_parquet('{ab_dir / "lowlevel_vectors.parquet"}')
            ) USING (mbid)"""
        )
        if args.exclude:
            excl = _write_exclude(args.exclude, work / "exclude.parquet")
            con.execute(
                f"CREATE TABLE targets AS SELECT mbid FROM ab ANTI JOIN read_parquet('{excl}') USING (mbid)"
            )
        else:
            con.execute("CREATE TABLE targets AS SELECT mbid FROM ab")

        con.execute(f"COPY targets TO '{work / 'targets.parquet'}' (FORMAT PARQUET)")
        log("target MBIDs", con.execute("SELECT count(*) FROM targets").fetchone()[0])

        con.execute(
            f"""COPY (
              SELECT r.mbid, r.akey, r.tkey, r.title, r.artist
              FROM read_parquet('{mb_dir / "recordings.parquet"}') r
              SEMI JOIN targets t USING (mbid)
            ) TO '{work / "tmeta.parquet"}' (FORMAT PARQUET)"""
        )
        log(
            "recordings with keys / missing from MB",
            con.execute(
                f"""SELECT
                  (SELECT count(*) FROM read_parquet('{work / "tmeta.parquet"}')),
                  (SELECT count(*) FROM targets ANTI JOIN read_parquet('{work / "tmeta.parquet"}') USING (mbid))"""
            ).fetchone(),
        )
        con.execute(
            f"""COPY (
              SELECT DISTINCT akey, tkey
              FROM read_parquet('{work / "tmeta.parquet"}')
              WHERE trim(akey) <> '' AND trim(tkey) <> ''
            ) TO '{work / "tkeys.parquet"}' (FORMAT PARQUET)"""
        )
        log(
            "valid distinct keys",
            con.execute(
                f"SELECT count(*) FROM read_parquet('{work / 'tkeys.parquet'}')"
            ).fetchone()[0],
        )
        con.close()

        # ------------------------------------------------ key uniqueness across MB
        con = _connect(args, duck)
        con.execute(f"CREATE VIEW tkeys AS SELECT * FROM read_parquet('{work / 'tkeys.parquet'}')")
        con.execute(
            f"""COPY (
              SELECT r.akey, r.tkey, count(DISTINCT r.mbid) AS key_mbid_count
              FROM read_parquet('{mb_dir / "recordings.parquet"}') r
              JOIN tkeys k ON r.akey = k.akey AND r.tkey = k.tkey
              GROUP BY 1, 2
            ) TO '{work / "key_amb.parquet"}' (FORMAT PARQUET)"""
        )
        con.execute(
            f"""COPY (
              SELECT m.mbid, m.akey, m.tkey,
                     coalesce(ka.key_mbid_count, 1)::INTEGER AS key_mbid_count,
                     (trim(m.akey) <> '' AND trim(m.tkey) <> '') AS valid_key,
                     (trim(m.akey) <> '' AND trim(m.tkey) <> ''
                      AND coalesce(ka.key_mbid_count, 1) = 1) AS unique_key,
                     (trim(m.akey) <> '' AND trim(m.tkey) <> ''
                      AND coalesce(ka.key_mbid_count, 1) > 1) AS ambiguous_key
              FROM read_parquet('{work / "tmeta.parquet"}') m
              LEFT JOIN read_parquet('{work / "key_amb.parquet"}') ka
                ON m.akey = ka.akey AND m.tkey = ka.tkey
            ) TO '{work / "flags.parquet"}' (FORMAT PARQUET)"""
        )
        log(
            "targets (total, valid key, unique, ambiguous)",
            con.execute(
                f"""SELECT count(*),
                           count(*) FILTER (WHERE valid_key),
                           count(*) FILTER (WHERE unique_key),
                           count(*) FILTER (WHERE ambiguous_key)
                    FROM read_parquet('{work / "flags.parquet"}')"""
            ).fetchone(),
        )
        if args.ambiguous_mode == "year":
            key_condition = "valid_key"
        else:
            key_condition = "unique_key"
        con.execute(
            f"""COPY (
              SELECT DISTINCT akey, tkey
              FROM read_parquet('{work / "flags.parquet"}')
              WHERE {key_condition}
            ) TO '{work / "lookup_keys.parquet"}' (FORMAT PARQUET)"""
        )
        log(
            "lookup keys",
            con.execute(
                f"SELECT count(*) FROM read_parquet('{work / 'lookup_keys.parquet'}')"
            ).fetchone()[0],
        )
        con.close()

        # ------------------------------------------------------------ embeat scan
        log("scanning embeat")
        con = _connect(args, duck)
        finite = " AND ".join(f"isfinite(CAST({t} AS DOUBLE))" for t in TARGETS)
        con.execute(
            f"""COPY (
              WITH e AS (
                SELECT
                  upper(regexp_replace(isrc, '[^A-Za-z0-9]', '', 'g')) AS isrc,
                  popularity, release_year,
                  {NORMAL.format(col="artist_name")} AS a0,
                  {NORMAL.format(col="track_name")} AS t0
                FROM read_parquet('{embeat}')
                WHERE isrc IS NOT NULL AND length(isrc) >= 12
                  AND {finite}
              )
              SELECT e.*
              FROM e
              SEMI JOIN read_parquet('{work / "lookup_keys.parquet"}') k
                ON k.akey = e.a0 AND k.tkey = e.t0
            ) TO '{work / "em_matches.parquet"}' (FORMAT PARQUET)"""
        )
        log(
            "embeat key matches (rows, ISRCs)",
            con.execute(
                f"SELECT count(*), count(DISTINCT isrc) FROM read_parquet('{work / 'em_matches.parquet'}')"
            ).fetchone(),
        )
        con.close()

        # ------------------------------------------------------------ selection
        con = _connect(args, duck)
        con.execute(f"CREATE VIEW flags AS SELECT * FROM read_parquet('{work / 'flags.parquet'}')")
        con.execute(
            f"CREATE VIEW em AS SELECT * FROM read_parquet('{work / 'em_matches.parquet'}')"
        )

        con.execute(
            """CREATE TABLE unique_links AS
            SELECT t.mbid, e.isrc,
                   max(e.popularity) AS popularity,
                   max(t.key_mbid_count)::INTEGER AS key_mbid_count,
                   max(e.release_year) AS embeat_year
            FROM flags t
            JOIN em e ON e.a0 = t.akey AND e.t0 = t.tkey
            WHERE t.unique_key
            GROUP BY 1, 2"""
        )

        if args.ambiguous_mode == "year":
            con.execute(
                f"""CREATE TABLE target_years AS
                SELECT y.mbid, y.year
                FROM read_parquet('{mb_dir / "recording_years.parquet"}') y
                JOIN flags t ON t.mbid = y.mbid
                WHERE t.ambiguous_key"""
            )
            con.execute(
                f"""CREATE TABLE amb_links AS
                SELECT t.mbid, e.isrc,
                       max(e.popularity) AS popularity,
                       max(t.key_mbid_count)::INTEGER AS key_mbid_count,
                       max(y.year)::INTEGER AS mb_year,
                       max(e.release_year)::INTEGER AS embeat_year
                FROM flags t
                JOIN target_years y USING (mbid)
                JOIN em e ON e.a0 = t.akey AND e.t0 = t.tkey
                WHERE t.ambiguous_key
                  AND y.year BETWEEN {YEAR_MIN} AND {YEAR_MAX}
                  AND e.release_year = y.year
                GROUP BY 1, 2"""
            )
            amb_sql = """
            UNION ALL
            SELECT r.mbid, r.isrc, 'artist_title_year' AS match_method,
                   r.key_mbid_count, r.popularity, r.mb_year, r.embeat_year
            FROM (
              SELECT *, row_number() OVER (
                PARTITION BY mbid ORDER BY popularity DESC NULLS LAST, isrc
              ) rn
              FROM amb_links
            ) r
            WHERE r.rn = 1"""
        else:
            amb_sql = ""

        con.execute(
            f"""COPY (
              WITH uniq_rank AS (
                SELECT *, row_number() OVER (
                  PARTITION BY mbid ORDER BY popularity DESC NULLS LAST, isrc
                ) rn
                FROM unique_links
              )
              SELECT r.mbid, r.isrc, 'artist_title_unique' AS match_method,
                     r.key_mbid_count, r.popularity,
                     NULL::INTEGER AS mb_year, r.embeat_year
              FROM uniq_rank r
              WHERE r.rn = 1
              {amb_sql}
            ) TO '{out}' (FORMAT PARQUET)"""
        )
        stats = con.execute(
            f"""SELECT match_method, count(*)
                FROM read_parquet('{out}')
                GROUP BY 1 ORDER BY 1"""
        ).fetchall()
        multi = con.execute(
            f"""SELECT count(*) FROM (
                  SELECT isrc FROM read_parquet('{out}')
                  GROUP BY 1 HAVING count(DISTINCT mbid) > 1
                )"""
        ).fetchone()[0]
        log("wrote matches by method", stats)
        log("ISRCs assigned to >1 MBID", multi)
        log("output", str(out))
        con.close()
    finally:
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embeat", required=True, help="embeat directory or parquet glob")
    ap.add_argument("--out", required=True, help="output matches parquet")
    ap.add_argument(
        "--ab", default=str(config.AB_DIR), help="AB dir with lowlevel_{numeric,vectors}.parquet"
    )
    ap.add_argument("--mb-dir", default=str(config.MB_DIR), help="MB tables directory")
    ap.add_argument(
        "--exclude",
        default=None,
        help="optional npz/parquet with mbid column to exclude (e.g. existing tags)",
    )
    ap.add_argument(
        "--ambiguous-mode",
        choices=("year", "none"),
        default="year",
        help="accept ambiguous keys only with exact release year, or skip them",
    )
    ap.add_argument("--memory-limit", default="3GB")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--temp-dir", default=str(config.TMP / "artist_title"))
    ap.add_argument("--keep-work", action="store_true")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
