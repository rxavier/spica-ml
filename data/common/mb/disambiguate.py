"""MusicBrainz release-aware disambiguation for ambiguous artist/title keys.

The basic ``resolve.py`` passes pick the lexicographically smallest MBID for a
normalised ``(artist, title)`` key.  Many songs have several MusicBrainz
recordings under the same key (live versions, rerecordings, compilations), so
that tie-break often selects an arbitrary one.  This module builds a candidate
table from the MusicBrainz core dump and ranks candidates by:

1. how many source albums match a candidate release or release-group title
2. number of official releases
3. earliest official release year
4. MBID as the final deterministic tie-break

The derived tables live in ``$SPICA_MB_DIR/derived``.  ``resolve.py`` applies
``key_resolution.parquet`` when it exists, and ``apply`` can rewrite existing
source play parquets in place (with backups).

Run on a machine with the raw MusicBrainz dump, the source plays, and the
current feature catalogue::

    python -m data.common.mb.disambiguate build
    python -m data.common.mb.disambiguate apply
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import time
from pathlib import Path

import duckdb

from data.common import config

NORMAL = "regexp_replace(lower(trim({col})), '[^a-z0-9]+', ' ', 'g')"
NORMAL_ALBUM = "regexp_replace(lower(trim({col})), '[^a-z0-9]+', ' ', 'g')"


def derived_dir() -> Path:
    path = config.MB_DIR / "derived"
    path.mkdir(parents=True, exist_ok=True)
    return path


def raw_dump_dir() -> Path:
    for path in (config.MB_DIR / "raw/mbdump", config.DUMP_DIR / "mb/mbdump"):
        if path.exists():
            return path
    raise FileNotFoundError(
        "raw MusicBrainz mbdump not found; expected "
        f"{config.MB_DIR / 'raw/mbdump'} or {config.DUMP_DIR / 'mb/mbdump'}"
    )


def connect(memory_limit: str, threads: int) -> duckdb.DuckDBPyConnection:
    config.TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory='{config.TMP / 'duckdb_disambiguate'}'")
    return con


def _tsv(raw: Path, name: str, cols: dict[str, str]) -> str:
    defs = ", ".join(f"'{k}': '{v}'" for k, v in cols.items())
    return (
        f"read_csv('{raw / name}', delim='\\t', header=false, quote='', escape='', "
        f"nullstr='\\N', columns={{{defs}}})"
    )


def _build_candidates(con: duckdb.DuckDBPyConnection, raw: Path, der: Path, t0: float) -> None:
    """Feature catalogue keys -> ambiguous candidates -> candidate metadata."""
    feature_tracks = config.FEATURES / "tracks.parquet"
    if not feature_tracks.exists():
        raise FileNotFoundError(feature_tracks)

    print("== feature tracks / candidate pairs", flush=True)
    con.execute(
        f"""CREATE TEMP TABLE ft_meta AS
        SELECT source, id, mbid, artist, title, album, "year",
          {NORMAL.format(col="artist")} AS a0,
          {NORMAL.format(col="title")}  AS t0
        FROM read_parquet('{feature_tracks}')"""
    )
    con.execute(f"COPY ft_meta TO '{der / 'ft_meta.parquet'}' (FORMAT PARQUET)")
    con.execute("CREATE TEMP TABLE keys AS SELECT DISTINCT a0,t0 FROM ft_meta")
    con.execute(
        f"""CREATE TEMP TABLE cand AS
        SELECT r.akey a0, r.tkey t0, r.mbid
        FROM read_parquet('{config.MB_DIR / "recordings.parquet"}') r
        SEMI JOIN keys k ON r.akey=k.a0 AND r.tkey=k.t0"""
    )
    con.execute(
        """CREATE TEMP TABLE kc AS
        SELECT a0, t0, count(*) AS n_cand, min(mbid) AS min_mbid
        FROM cand GROUP BY 1,2 HAVING count(*) > 1"""
    )
    con.execute(
        f"COPY kc TO '{der / 'ambiguous_keys.parquet'}' (FORMAT PARQUET)"
    )
    con.execute(
        """CREATE TEMP TABLE amb_cand AS
        SELECT c.a0, c.t0, c.mbid
        FROM cand c JOIN kc k USING(a0,t0)"""
    )
    con.execute(f"COPY amb_cand TO '{der / 'ambiguous_candidates.parquet'}' (FORMAT PARQUET)")
    con.execute(
        """CREATE TEMP TABLE cand_mbids AS
        SELECT DISTINCT mbid FROM amb_cand
        UNION SELECT DISTINCT mbid FROM ft_meta WHERE mbid IS NOT NULL"""
    )
    print(
        "ft",
        con.execute("SELECT count(*) FROM ft_meta").fetchone()[0],
        "keys",
        con.execute("SELECT count(*) FROM keys").fetchone()[0],
        "cand",
        con.execute("SELECT count(*) FROM cand").fetchone()[0],
        "amb_keys",
        con.execute("SELECT count(*) FROM kc").fetchone()[0],
        "amb_cand",
        con.execute("SELECT count(*) FROM amb_cand").fetchone()[0],
        "cand_mbids",
        con.execute("SELECT count(*) FROM cand_mbids").fetchone()[0],
        "sec",
        round(time.time() - t0, 1),
        flush=True,
    )
    con.execute("DROP TABLE cand")
    con.execute("DROP TABLE amb_cand")
    con.execute("DROP TABLE keys")

    print("== raw MB tables", flush=True)
    con.execute(
        f"""CREATE VIEW rec_raw AS SELECT * FROM {_tsv(raw, 'recording', {
            'id': 'BIGINT', 'gid': 'VARCHAR', 'name': 'VARCHAR',
            'artist_credit': 'BIGINT', 'length': 'INTEGER', 'comment': 'VARCHAR',
            'edits_pending': 'INTEGER', 'last_updated': 'VARCHAR', 'video': 'VARCHAR',
        })}"""
    )
    con.execute(
        f"""CREATE VIEW ac_raw AS SELECT * FROM {_tsv(raw, 'artist_credit', {
            'id': 'BIGINT', 'name': 'VARCHAR', 'artist_count': 'INTEGER',
            'ref_count': 'BIGINT', 'created': 'VARCHAR', 'edits_pending': 'INTEGER',
            'gid': 'VARCHAR',
        })}"""
    )
    con.execute(
        f"""CREATE VIEW status_raw AS SELECT * FROM {_tsv(raw, 'release_status', {
            'id': 'BIGINT', 'name': 'VARCHAR', 'parent': 'VARCHAR',
            'child_order': 'INTEGER', 'description': 'VARCHAR', 'gid': 'VARCHAR',
        })}"""
    )
    print("candidate recordings", flush=True)
    con.execute(
        """CREATE TEMP TABLE c_rec AS
        SELECT c.mbid, r.id AS rec_id, r.name AS rec_name, r.artist_credit AS rec_ac,
               r.length AS rec_length_ms, r.video AS video, ac.name AS rec_artist
        FROM rec_raw r JOIN cand_mbids c ON r.gid = c.mbid
        LEFT JOIN ac_raw ac ON ac.id = r.artist_credit"""
    )
    print(
        "c_rec",
        con.execute("SELECT count(*), count(rec_length_ms) FROM c_rec").fetchone(),
        round(time.time() - t0, 1),
        flush=True,
    )
    con.execute(f"COPY c_rec TO '{der / 'candidate_recordings.parquet'}' (FORMAT PARQUET)")
    con.execute("DROP TABLE cand_mbids")

    con.execute(
        f"""CREATE VIEW track_raw AS SELECT * FROM {_tsv(raw, 'track', {
            'id': 'BIGINT', 'gid': 'VARCHAR', 'recording': 'BIGINT',
            'medium': 'BIGINT', 'position': 'INTEGER', 'number': 'VARCHAR',
            'name': 'VARCHAR', 'artist_credit': 'BIGINT', 'length': 'INTEGER',
            'edits_pending': 'INTEGER', 'last_updated': 'VARCHAR',
            'is_data_track': 'VARCHAR',
        })}"""
    )
    con.execute(
        f"""CREATE VIEW medium_raw AS SELECT * FROM {_tsv(raw, 'medium', {
            'id': 'BIGINT', 'release': 'BIGINT', 'position': 'INTEGER',
            'format': 'VARCHAR', 'name': 'VARCHAR', 'edits_pending': 'INTEGER',
            'last_updated': 'VARCHAR', 'track_count': 'BIGINT', 'gid': 'VARCHAR',
        })}"""
    )
    con.execute(
        f"""CREATE VIEW release_raw AS SELECT * FROM {_tsv(raw, 'release', {
            'id': 'BIGINT', 'gid': 'VARCHAR', 'name': 'VARCHAR',
            'artist_credit': 'BIGINT', 'release_group': 'BIGINT',
            'status': 'VARCHAR', 'packaging': 'VARCHAR', 'language': 'VARCHAR',
            'script': 'VARCHAR', 'barcode': 'VARCHAR', 'comment': 'VARCHAR',
            'edits_pending': 'INTEGER', 'quality': 'VARCHAR', 'last_updated': 'VARCHAR',
        })}"""
    )
    con.execute(
        f"""CREATE VIEW rg_raw AS SELECT * FROM {_tsv(raw, 'release_group', {
            'id': 'BIGINT', 'gid': 'VARCHAR', 'name': 'VARCHAR',
            'artist_credit': 'BIGINT', 'type': 'INTEGER', 'comment': 'VARCHAR',
            'edits_pending': 'INTEGER', 'last_updated': 'VARCHAR',
        })}"""
    )
    con.execute(
        f"""CREATE VIEW rc_raw AS SELECT * FROM {_tsv(raw, 'release_country', {
            'release': 'BIGINT', 'country': 'BIGINT', 'date_year': 'INTEGER',
            'date_month': 'INTEGER', 'date_day': 'INTEGER',
        })}"""
    )

    print("candidate tracks", flush=True)
    con.execute(
        """CREATE TEMP TABLE c_track AS
        SELECT c.mbid, t.id AS track_id, t.recording, t.medium, t.position
        FROM track_raw t JOIN c_rec c ON c.rec_id = t.recording"""
    )
    print(
        "c_track",
        con.execute("SELECT count(*), count(DISTINCT mbid) FROM c_track").fetchone(),
        round(time.time() - t0, 1),
        flush=True,
    )
    con.execute(
        """CREATE TEMP TABLE c_rel AS
        SELECT DISTINCT c.mbid, c.track_id, rel.id AS release_id, rel.name AS release_name,
               rel.status AS status_id, s.name AS status_name,
               rg.id AS rg_id, rg.name AS rg_name, rg.type AS rg_type
        FROM c_track c
        JOIN medium_raw m ON m.id = c.medium
        JOIN release_raw rel ON rel.id = m.release
        LEFT JOIN rg_raw rg ON rg.id = rel.release_group
        LEFT JOIN status_raw s ON s.id = TRY_CAST(rel.status AS BIGINT)"""
    )
    print(
        "c_rel",
        con.execute("SELECT count(*), count(DISTINCT mbid), count(DISTINCT release_id) FROM c_rel").fetchone(),
        round(time.time() - t0, 1),
        flush=True,
    )
    con.execute("DROP TABLE c_track")
    con.execute(
        f"""COPY (
            SELECT mbid, release_id, release_name, rg_id, rg_name, rg_type, status_name
            FROM c_rel
        ) TO '{der / 'candidate_releases.parquet'}' (FORMAT PARQUET)"""
    )
    con.execute(
        """CREATE TEMP TABLE agg_rel AS
        SELECT mbid,
          count(DISTINCT release_id) AS n_releases,
          count(DISTINCT release_id) FILTER (WHERE lower(status_name)='official') AS n_official,
          count(DISTINCT release_id) FILTER (WHERE lower(status_name)='bootleg') AS n_bootleg,
          count(DISTINCT release_id) FILTER (WHERE rg_type=1) AS n_album,
          count(DISTINCT release_id) FILTER (WHERE rg_type=2) AS n_single,
          count(DISTINCT release_id) FILTER (WHERE rg_type=3) AS n_ep,
          count(DISTINCT release_id) FILTER (WHERE rg_type=4) AS n_broadcast,
          count(DISTINCT release_id) FILTER (WHERE rg_type=5) AS n_other,
          count(DISTINCT release_id) FILTER (WHERE rg_type IS NULL) AS n_nogroup,
          count(DISTINCT rg_id) AS n_groups
        FROM c_rel GROUP BY mbid"""
    )
    con.execute(
        f"COPY agg_rel TO '{der / 'candidate_release_stats.parquet'}' (FORMAT PARQUET)"
    )
    con.execute(
        """CREATE TEMP TABLE c_off AS
        SELECT mbid, release_id FROM c_rel WHERE lower(status_name)='official'"""
    )
    con.execute(
        """CREATE TEMP TABLE dates AS
        SELECT o.mbid,
          min(rc.date_year) FILTER (WHERE rc.date_year BETWEEN 1860 AND 2030) AS earliest_official_year,
          min(TRY_CAST(lpad(rc.date_year::VARCHAR,4,'0')||'-'||lpad(coalesce(rc.date_month,0)::VARCHAR,2,'0')||'-'||lpad(coalesce(rc.date_day,0)::VARCHAR,2,'0') AS DATE))
            FILTER (WHERE rc.date_year BETWEEN 1860 AND 2030) AS earliest_official_date,
          count(DISTINCT o.release_id) AS n_official_with_date
        FROM c_off o JOIN rc_raw rc ON rc.release=o.release_id
        GROUP BY mbid"""
    )
    con.execute(
        """CREATE TEMP TABLE rec_meta AS
        SELECT r.mbid, r.rec_id, r.rec_name, r.rec_artist, r.rec_length_ms, r.video,
          coalesce(ar.n_releases,0) n_releases,
          coalesce(ar.n_official,0) n_official,
          coalesce(ar.n_bootleg,0) n_bootleg,
          coalesce(ar.n_album,0) n_album,
          coalesce(ar.n_single,0) n_single,
          coalesce(ar.n_ep,0) n_ep,
          coalesce(ar.n_broadcast,0) n_broadcast,
          coalesce(ar.n_other,0) n_other,
          coalesce(ar.n_groups,0) n_groups,
          d.earliest_official_year, d.earliest_official_date
        FROM c_rec r
        LEFT JOIN agg_rel ar USING(mbid)
        LEFT JOIN dates d USING(mbid)"""
    )
    con.execute(f"COPY rec_meta TO '{der / 'candidate_rec_meta.parquet'}' (FORMAT PARQUET)")
    print(
        "rec_meta",
        con.execute(
            "SELECT count(*), count(rec_length_ms), count(earliest_official_year) FROM rec_meta"
        ).fetchone(),
        round(time.time() - t0, 1),
        flush=True,
    )


def _build_source_meta(con: duckdb.DuckDBPyConnection, der: Path) -> None:
    con.execute(f"CREATE TEMP TABLE ak AS SELECT a0,t0 FROM read_parquet('{der / 'ambiguous_keys.parquet'}')")
    con.execute(f"CREATE TEMP TABLE ft AS SELECT * FROM read_parquet('{der / 'ft_meta.parquet'}')")
    con.execute(
        "CREATE TEMP TABLE sn (source VARCHAR, a0 VARCHAR, t0 VARCHAR, dur DOUBLE, ry DOUBLE, n BIGINT)"
    )
    con.execute(
        "CREATE TEMP TABLE sa (source VARCHAR, a0 VARCHAR, t0 VARCHAR, album_norm VARCHAR, album_raw VARCHAR, n BIGINT)"
    )
    for path in sorted(glob.glob(str(config.DATA / "*" / "plays.parquet"))):
        cols = {
            r[0]
            for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()
        }
        if "duration" not in cols and "release_year" not in cols:
            continue
        dur_expr = (
            "approx_quantile(TRY_CAST(duration AS DOUBLE), 0.5) "
            "FILTER (WHERE TRY_CAST(duration AS DOUBLE) > 0)"
            if "duration" in cols
            else "NULL::DOUBLE"
        )
        ry_expr = (
            "approx_quantile(TRY_CAST(release_year AS INTEGER), 0.5) "
            "FILTER (WHERE TRY_CAST(release_year AS INTEGER) BETWEEN 1900 AND 2026)"
            if "release_year" in cols
            else "NULL::DOUBLE"
        )
        con.execute(
            f"""INSERT INTO sn
            SELECT p.station, k.a0, k.t0, {dur_expr}, {ry_expr}, count(*)
            FROM read_parquet('{path}') p
            JOIN ak k ON k.a0={NORMAL.format(col='p.artist')} AND k.t0={NORMAL.format(col='p.title')}
            GROUP BY 1,2,3"""
        )
        if "album" in cols:
            con.execute(
                f"""INSERT INTO sa
                SELECT p.station, k.a0, k.t0, {NORMAL_ALBUM.format(col='p.album')},
                       any_value(p.album), count(*)
                FROM read_parquet('{path}') p
                JOIN ak k ON k.a0={NORMAL.format(col='p.artist')} AND k.t0={NORMAL.format(col='p.title')}
                WHERE p.album IS NOT NULL AND trim(CAST(p.album AS VARCHAR))<>''
                GROUP BY 1,2,3,4"""
            )
    con.execute(
        f"""INSERT INTO sa
        SELECT f.source, f.a0, f.t0, {NORMAL_ALBUM.format(col='f.album')},
               any_value(f.album), count(*)
        FROM ft f JOIN ak k ON k.a0=f.a0 AND k.t0=f.t0
        WHERE f.album IS NOT NULL AND trim(CAST(f.album AS VARCHAR))<>''
        GROUP BY 1,2,3,4"""
    )
    con.execute(f"COPY sn TO '{der / 'source_numeric.parquet'}' (FORMAT PARQUET)")
    con.execute(f"COPY sa TO '{der / 'source_albums.parquet'}' (FORMAT PARQUET)")


def _resolve_keys(con: duckdb.DuckDBPyConnection, der: Path, t0: float) -> None:
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE sn AS SELECT DISTINCT source,a0,t0 FROM read_parquet('{der / 'source_numeric.parquet'}')"""
    )
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE sa AS SELECT source,a0,t0,album_norm FROM read_parquet('{der / 'source_albums.parquet'}')"""
    )
    con.execute(f"CREATE TEMP TABLE cand AS SELECT a0,t0,mbid FROM read_parquet('{der / 'ambiguous_candidates.parquet'}')")
    con.execute(f"CREATE TEMP TABLE rm AS SELECT * FROM read_parquet('{der / 'candidate_rec_meta.parquet'}')")
    con.execute(f"CREATE TEMP TABLE cr AS SELECT mbid,release_name,rg_name FROM read_parquet('{der / 'candidate_releases.parquet'}')")
    con.execute(
        f"""CREATE TEMP TABLE cm AS
        SELECT c.a0,c.t0,c.mbid,
          coalesce(r.n_official,0) AS n_official,
          coalesce(r.n_releases,0) AS n_releases,
          r.n_bootleg, r.n_album, r.n_single, r.n_ep, r.n_broadcast, r.n_other,
          r.earliest_official_year, r.rec_length_ms/1000.0 AS rec_len,
          y.year AS mb_year
        FROM cand c
        LEFT JOIN rm r USING(mbid)
        LEFT JOIN (
          SELECT y.mbid,y.year
          FROM read_parquet('{config.MB_DIR / 'recording_years.parquet'}') y
          SEMI JOIN (SELECT DISTINCT mbid FROM cand) u USING(mbid)
        ) y USING(mbid)"""
    )
    con.execute(
        """CREATE TEMP TABLE ctitle AS
        SELECT DISTINCT mbid,
          regexp_replace(lower(trim(release_name)), '[^a-z0-9]+', ' ', 'g') album_norm
        FROM cr
        WHERE release_name IS NOT NULL AND trim(release_name)<>''
          AND mbid IN (SELECT DISTINCT mbid FROM cand)
        UNION
        SELECT DISTINCT mbid,
          regexp_replace(lower(trim(rg_name)), '[^a-z0-9]+', ' ', 'g') album_norm
        FROM cr
        WHERE rg_name IS NOT NULL AND trim(rg_name)<>''
          AND mbid IN (SELECT DISTINCT mbid FROM cand)"""
    )
    con.execute(
        """CREATE TEMP TABLE alb AS
        SELECT sa.source,sa.a0,sa.t0,c.mbid,count(*) AS hits
        FROM sa JOIN cand c ON c.a0=sa.a0 AND c.t0=sa.t0
        JOIN ctitle t ON t.mbid=c.mbid AND t.album_norm=sa.album_norm
        GROUP BY 1,2,3,4"""
    )
    con.execute(f"COPY alb TO '{der / 'album_hits.parquet'}' (FORMAT PARQUET)")
    con.execute("CREATE TEMP TABLE key_res (source VARCHAR, a0 VARCHAR, t0 VARCHAR, new_mbid VARCHAR)")
    sources = [r[0] for r in con.execute("SELECT DISTINCT source FROM sn ORDER BY 1").fetchall()]
    for src in sources:
        t = time.time()
        con.execute(
            """INSERT INTO key_res
            SELECT source,a0,t0,new_mbid FROM (
              SELECT s.source,s.a0,s.t0,c.mbid AS new_mbid,
                row_number() OVER (
                  PARTITION BY s.source,s.a0,s.t0
                  ORDER BY coalesce(a.hits,0) DESC,
                           coalesce(cm.n_official,0) DESC,
                           cm.mb_year ASC NULLS LAST,
                           c.mbid
                ) rn
              FROM (SELECT DISTINCT source,a0,t0 FROM sn WHERE source=?) s
              JOIN cand c ON c.a0=s.a0 AND c.t0=s.t0
              LEFT JOIN alb a ON a.source=s.source AND a.a0=s.a0 AND a.t0=s.t0 AND a.mbid=c.mbid
              LEFT JOIN cm ON cm.a0=s.a0 AND cm.t0=s.t0 AND cm.mbid=c.mbid
            ) WHERE rn=1""",
            [src],
        )
        print("keyres", src, round(time.time() - t, 1), flush=True)
    print(
        "key_res",
        con.execute("SELECT count(*), count(DISTINCT source) FROM key_res").fetchone(),
        round(time.time() - t0, 1),
        flush=True,
    )
    con.execute(f"COPY key_res TO '{der / 'key_resolution.parquet'}' (FORMAT PARQUET)")


def build(memory_limit: str = "12GB", threads: int = 8) -> None:
    t0 = time.time()
    der = derived_dir()
    con = connect(memory_limit, threads)
    try:
        _build_candidates(con, raw_dump_dir(), der, t0)
        print("== source metadata", flush=True)
        _build_source_meta(con, der)
        print("== key resolution", flush=True)
        _resolve_keys(con, der, t0)
    finally:
        con.close()
    print(f"disambiguation done in {time.time() - t0:.1f}s -> {der}", flush=True)


def _unique_isrc(con: duckdb.DuckDBPyConnection, der: Path) -> None:
    con.execute(
        f"""CREATE TEMP TABLE iu AS
        SELECT upper(isrc) AS isrc, min(mbid) AS mbid
        FROM read_parquet('{config.MB_DIR / 'isrc_map.parquet'}')
        WHERE isrc IS NOT NULL
        GROUP BY 1 HAVING count(DISTINCT mbid)=1"""
    )


def apply(
    memory_limit: str = "8GB",
    threads: int = 6,
    backup_dir: Path | None = None,
) -> None:
    """Rewrite source plays from derived key_resolution.parquet, with backups."""
    der = derived_dir()
    key_path = der / "key_resolution.parquet"
    if not key_path.exists():
        raise FileNotFoundError(f"{key_path}; run `disambiguate build` first")
    backup = backup_dir or (config.DATA / "plays_backup")
    backup.mkdir(parents=True, exist_ok=True)
    con = connect(memory_limit, threads)
    try:
        con.execute(f"CREATE TEMP TABLE kr AS SELECT * FROM read_parquet('{key_path}')")
        _unique_isrc(con, der)
        for path in sorted(glob.glob(str(config.DATA / "*" / "plays.parquet"))):
            src = os.path.basename(os.path.dirname(path))
            cols = {
                r[0]
                for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{path}')").fetchall()
            }
            bak = backup / f"{src}.plays.parquet"
            if not bak.exists():
                shutil.copy2(path, bak)
            out = f"{path}.new"
            has_isrc = "isrc" in cols
            has_mbid = "mbid" in cols
            join_isrc = "LEFT JOIN iu ON iu.isrc = upper(p.isrc)" if has_isrc else ""
            parts = []
            if has_isrc:
                parts.append("iu.mbid")
            parts.append("kr.new_mbid")
            if has_mbid:
                parts.append("p.mbid")
            expr = f"coalesce({', '.join(parts)})"
            select = f"p.* REPLACE ({expr} AS mbid)" if has_mbid else f"p.*, {expr} AS mbid"
            con.execute(
                f"""COPY (
                  SELECT {select}
                  FROM read_parquet('{path}') p
                  {join_isrc}
                  LEFT JOIN kr ON kr.source = p.station
                    AND kr.a0 = {NORMAL.format(col='p.artist')}
                    AND kr.t0 = {NORMAL.format(col='p.title')}
                ) TO '{out}' (FORMAT PARQUET)"""
            )
            os.replace(out, path)
            print("updated", src, flush=True)
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Release-aware MusicBrainz MBID disambiguation.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build derived disambiguation tables and key_resolution")
    b.add_argument("--memory-limit", default="12GB")
    b.add_argument("--threads", type=int, default=8)
    a = sub.add_parser("apply", help="rewrite source plays with key_resolution (with backups)")
    a.add_argument("--memory-limit", default="8GB")
    a.add_argument("--threads", type=int, default=6)
    a.add_argument("--backup-dir", default=None)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args.memory_limit, args.threads)
    else:
        apply(args.memory_limit, args.threads, Path(args.backup_dir) if args.backup_dir else None)


if __name__ == "__main__":
    main()
