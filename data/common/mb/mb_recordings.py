"""Build a full MusicBrainz recording artist/title index from the core dump."""

from __future__ import annotations

import subprocess

import duckdb

from data.common import config
from data.common.mb import dump

ARCHIVE = config.DUMP_DIR / "mb/mbdump.tar.bz2"
DUMP = config.DUMP_DIR / "mb/mbdump"
SIMPLE = config.MB_DIR / "simple"
OUT = config.MB_DIR / "recordings.parquet"


def extract():
    DUMP.mkdir(parents=True, exist_ok=True)
    for f in ("recording", "artist_credit"):
        target = DUMP / f
        if dump.stale(target, ARCHIVE):
            print("extracting", f, flush=True)
            subprocess.run(
                ["tar", "-xjf", str(ARCHIVE), "-C", str(DUMP.parent), f"mbdump/{f}"], check=True
            )
            dump.mark(target, ARCHIVE)


def cut():
    SIMPLE.mkdir(parents=True, exist_ok=True)
    fields = {"recording": [1, 2, 3, 4], "artist_credit": [1, 2]}
    for t, fs in fields.items():
        src = DUMP / t
        dst = SIMPLE / f"{t}.tsv"
        if not dump.stale(dst, ARCHIVE):
            continue
        print("cut", t, flush=True)
        with dst.open("wb") as fh:
            subprocess.run(
                ["cut", "-f" + ",".join(str(x) for x in fs), str(src)], stdout=fh, check=True
            )
        dump.mark(dst, ARCHIVE)


def build():
    extract()
    cut()
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute(f"SET temp_directory='{config.MB_DIR / 'tmp'}'")
    con.execute(
        f"""CREATE VIEW rec AS SELECT * FROM read_csv('{SIMPLE / "recording.tsv"}', delim='\\t', header=false, quote='', escape='', nullstr='\\N', columns={{'id':'BIGINT','gid':'VARCHAR','name':'VARCHAR','artist_credit':'BIGINT'}})"""
    )
    con.execute(
        f"""CREATE VIEW ac AS SELECT * FROM read_csv('{SIMPLE / "artist_credit.tsv"}', delim='\\t', header=false, quote='', escape='', nullstr='\\N', columns={{'id':'BIGINT','name':'VARCHAR'}})"""
    )
    con.execute(f"""
    COPY (
      SELECT rec.gid mbid, rec.name title, ac.name artist,
             regexp_replace(lower(ac.name), '[^a-z0-9]+', ' ', 'g') akey,
             regexp_replace(lower(rec.name), '[^a-z0-9]+', ' ', 'g') tkey
      FROM rec JOIN ac ON ac.id=rec.artist_credit
      WHERE rec.gid IS NOT NULL AND rec.name IS NOT NULL
    ) TO '{OUT}' (FORMAT PARQUET)
    """)
    print(
        "rows", con.execute(f"SELECT count(*) FROM read_parquet('{OUT}')").fetchone()[0], flush=True
    )


if __name__ == "__main__":
    build()
