"""Build recording -> earliest official release year from the MB core dump."""

from __future__ import annotations

import subprocess

import duckdb

from data.common import config
from data.common.mb import dump

ARCHIVE = config.DUMP_DIR / "mb/mbdump.tar.bz2"
DUMP = config.DUMP_DIR / "mb/mbdump"
SIMPLE = config.MB_DIR / "simple"
OUT = config.MB_DIR / "recording_years.parquet"

FIELDS = {
    "release": [1, 2, 3, 4, 5, 6],
    "release_country": [1, 2, 3, 4, 5],
    "medium": [1, 2],
    "track": [1, 3, 4],
    "recording": [1, 2],
    "release_status": [1, 2],
    "release_group": [1, 2, 3, 4, 5],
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
    "release_country": {
        "release": "BIGINT",
        "country": "BIGINT",
        "date_year": "INTEGER",
        "date_month": "INTEGER",
        "date_day": "INTEGER",
    },
    "medium": {"id": "BIGINT", "release": "BIGINT"},
    "track": {"id": "BIGINT", "recording": "BIGINT", "medium": "BIGINT"},
    "recording": {"id": "BIGINT", "gid": "VARCHAR"},
    "release_status": {"id": "BIGINT", "name": "VARCHAR"},
    "release_group": {
        "id": "BIGINT",
        "gid": "VARCHAR",
        "name": "VARCHAR",
        "artist_credit": "BIGINT",
        "type": "INTEGER",
    },
}


def extract():
    DUMP.mkdir(parents=True, exist_ok=True)
    need = [t for t in FIELDS if dump.stale(DUMP / t, ARCHIVE)]
    if need:
        subprocess.run(
            ["tar", "-xjf", str(ARCHIVE), "-C", str(DUMP.parent)] + [f"mbdump/{t}" for t in need],
            check=True,
        )
        for t in need:
            dump.mark(DUMP / t, ARCHIVE)


def cut():
    SIMPLE.mkdir(parents=True, exist_ok=True)
    for t, fs in FIELDS.items():
        src = DUMP / t
        dst = SIMPLE / f"{t}_years.tsv"
        if not dump.stale(dst, ARCHIVE):
            continue
        with dst.open("wb") as fh:
            subprocess.run(
                ["cut", "-f" + ",".join(str(x) for x in fs), str(src)], stdout=fh, check=True
            )
        dump.mark(dst, ARCHIVE)


def run():
    extract()
    cut()
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute(f"SET temp_directory='{config.MB_DIR / 'tmp'}'")
    for t, s in SCHEMAS.items():
        cols = ", ".join(f"'{k}': '{v}'" for k, v in s.items())
        con.execute(
            f"CREATE TABLE {t} AS SELECT * FROM read_csv('{SIMPLE / (t + '_years.tsv')}',delim='\\t',header=false,quote='',escape='',nullstr='\\N',columns={{{cols}}})"
        )
    con.execute(f"""
    COPY (
      SELECT rec.gid mbid, min(rc.date_year) AS "year"
      FROM release rel
      JOIN release_status rs ON rs.id=rel.status AND lower(rs.name)='official'
      JOIN release_country rc ON rc.release=rel.id
      JOIN medium m ON m.release=rel.id
      JOIN track tr ON tr.medium=m.id
      JOIN recording rec ON rec.id=tr.recording
      WHERE rc.date_year BETWEEN 1900 AND 2026
      GROUP BY rec.gid
    ) TO '{OUT}' (FORMAT PARQUET)
    """)
    print("rows", con.execute(f"SELECT count(*) FROM read_parquet('{OUT}')").fetchone()[0])


if __name__ == "__main__":
    run()
