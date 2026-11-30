"""Build release-group -> release -> recording mapping from the MB core dump."""

from __future__ import annotations

import subprocess

import duckdb
import polars as pl

from .. import config

MB = config.MB_DIR
DUMP = MB / "mbdump"
ARCHIVE = MB / "mbdump.tar.bz2"
OUT = MB / "release_group_tracks.parquet"
SIMPLE = MB / "simple"
CURRENT = config.THECURRENT_DIR / "tracks.parquet"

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
    if all((DUMP / f).exists() for f in FILES):
        return
    if not ARCHIVE.exists():
        raise FileNotFoundError(ARCHIVE)
    DUMP.mkdir(parents=True, exist_ok=True)
    print("extracting selected MB tables...", flush=True)
    subprocess.run(
        ["tar", "-xjf", str(ARCHIVE), "-C", str(MB)] + [f"mbdump/{f}" for f in FILES], check=True
    )


def simplify():
    SIMPLE.mkdir(parents=True, exist_ok=True)
    for t, fields in FIELDS.items():
        src = DUMP / t
        dst = SIMPLE / f"{t}.tsv"
        if dst.exists() and dst.stat().st_size > 0:
            continue
        print("cut", t, flush=True)
        with dst.open("wb") as fh:
            subprocess.run(
                ["cut", "-f" + ",".join(str(x) for x in fields), str(src)], stdout=fh, check=True
            )


def run():
    extract()
    simplify()
    wanted = pl.read_parquet(CURRENT)["album_mbid"].drop_nulls().unique().to_list()
    wanted = [x for x in wanted if x]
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
    run()
