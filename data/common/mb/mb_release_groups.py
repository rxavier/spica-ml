"""Build a release-group -> release -> recording mapping from the MB core dump.

Used to resolve a source that only carries an album/release-group id, where the
recording has to be found through the tracklist. KEXP resolves by recording MBID
and Deezer by ISRC, so neither needs this; it is kept for album-only sources.

Only the release groups you ask for are extracted — building the mapping for the
whole dump is millions of rows — so pass a parquet with an ``album_mbid`` column.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import duckdb
import polars as pl

from data.common import config
from data.common.mb import dump

MB = config.MB_DIR
DUMP = config.DUMP_DIR / "mb/mbdump"
ARCHIVE = config.DUMP_DIR / "mb/mbdump.tar.bz2"
OUT = MB / "release_group_tracks.parquet"
SIMPLE = MB / "simple"

FILES = ["release", "release_group", "medium", "track", "recording", "artist_credit"]
FIELDS = {
    "release": [1, 2, 3, 4, 5, 6],
    "release_group": [1, 2, 3, 4, 5],
    "medium": [1, 2, 3],
    "track": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    "recording": [1, 2, 3, 4, 5],
    "artist_credit": [1, 2],
}
SCHEMAS = {
    "release": {
        "id": "BIGINT",
        "gid": "VARCHAR",
        "name": "VARCHAR",
        "artist_credit": "BIGINT",
        "release_group": "BIGINT",
        "status": "BIGINT",
    },
    "release_group": {
        "id": "BIGINT",
        "gid": "VARCHAR",
        "name": "VARCHAR",
        "artist_credit": "BIGINT",
        "type": "BIGINT",
    },
    "medium": {"id": "BIGINT", "release": "BIGINT", "position": "BIGINT"},
    "track": {
        "id": "BIGINT",
        "gid": "VARCHAR",
        "recording": "BIGINT",
        "medium": "BIGINT",
        "position": "BIGINT",
        "number": "VARCHAR",
        "name": "VARCHAR",
        "artist_credit": "BIGINT",
        "length": "BIGINT",
    },
    "recording": {
        "id": "BIGINT",
        "gid": "VARCHAR",
        "name": "VARCHAR",
        "artist_credit": "BIGINT",
        "length": "BIGINT",
    },
    "artist_credit": {"id": "BIGINT", "name": "VARCHAR"},
}


def extract():
    need = [f for f in FILES if dump.stale(DUMP / f, ARCHIVE)]
    if not need:
        return
    if not ARCHIVE.exists():
        raise FileNotFoundError(ARCHIVE)
    DUMP.mkdir(parents=True, exist_ok=True)
    print("extracting", len(need), "MB tables...", flush=True)
    subprocess.run(
        ["tar", "-xjf", str(ARCHIVE), "-C", str(DUMP.parent)] + [f"mbdump/{f}" for f in need],
        check=True,
    )
    for f in need:
        dump.mark(DUMP / f, ARCHIVE)


def simplify():
    SIMPLE.mkdir(parents=True, exist_ok=True)
    for t, fields in FIELDS.items():
        src = DUMP / t
        dst = SIMPLE / f"{t}.tsv"
        if not dump.stale(dst, ARCHIVE):
            continue
        print("cut", t, flush=True)
        with dst.open("wb") as fh:
            subprocess.run(
                ["cut", "-f" + ",".join(str(x) for x in fields), str(src)], stdout=fh, check=True
            )
        dump.mark(dst, ARCHIVE)


def run(wanted_path: Path):
    extract()
    simplify()
    wanted = pl.read_parquet(wanted_path)["album_mbid"].drop_nulls().unique().to_list()
    wanted = [x for x in wanted if x]
    if not wanted:
        raise SystemExit(f"{wanted_path} has no album_mbid values")
    print("wanted release groups", len(wanted), flush=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute(f"SET temp_directory='{MB / 'tmp'}'")
    for t in FILES:
        cols = ", ".join(f"'{k}': '{v}'" for k, v in SCHEMAS[t].items())
        large = "VIEW" if t in ("track", "recording", "medium") else "TABLE"
        con.execute(
            f"CREATE {large} {t} AS SELECT * FROM read_csv('{SIMPLE / (t + '.tsv')}', delim='\\t', header=false, quote='', escape='', nullstr='\\N', columns={{{cols}}})"
        )
        print("loaded", t, flush=True)
    con.execute("CREATE TABLE wanted(gid VARCHAR)")
    con.executemany("INSERT INTO wanted VALUES (?)", [(x,) for x in wanted])
    con.execute(
        "CREATE TABLE rg AS SELECT id, gid FROM release_group WHERE gid IN (SELECT gid FROM wanted)"
    )
    con.execute("""CREATE TABLE rel AS
      SELECT r.id release_id, r.gid release_gid, r.name release_name, r.artist_credit, rg.gid release_group_gid
      FROM release r JOIN rg ON rg.id=r.release_group""")
    con.execute(f"""COPY (
      SELECT rel.release_group_gid, rel.release_gid, rec.gid mbid,
             tr.name title, ac.name artist, tr.medium, tr.position track_pos
      FROM rel
      JOIN medium m ON m.release=rel.release_id
      JOIN track tr ON tr.medium=m.id
      JOIN recording rec ON rec.id=tr.recording
      JOIN artist_credit ac ON ac.id=rec.artist_credit
      WHERE rec.gid IS NOT NULL
    ) TO '{OUT}' (FORMAT PARQUET)""")
    print(
        "rows", con.execute(f"SELECT count(*) FROM read_parquet('{OUT}')").fetchone()[0], flush=True
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--wanted", required=True, help="parquet with an album_mbid column (release-group GIDs)"
    )
    run(Path(ap.parse_args().wanted))
