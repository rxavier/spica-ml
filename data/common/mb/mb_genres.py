"""Build canonical full-dump MusicBrainz genre tables."""

from __future__ import annotations

import subprocess

import duckdb

from data.common import config
from data.common.mb import dump

ARCHIVE = config.DUMP_DIR / "mb/mbdump.tar.bz2"
DERIVED = config.DUMP_DIR / "mb/mbdump-derived.tar.bz2"
DUMP = config.DUMP_DIR / "mb/mbdump"
SIMPLE = config.MB_DIR / "simple"
MB = config.MB_DIR

FIELDS = {
    "genre": [1, 2, 3],
    "tag": [1, 2, 3],
    "recording_tag": [1, 2, 3],
    "artist_tag": [1, 2, 3],
    "artist": [1, 2, 3],
    "artist_alias": [1, 2, 3],
    "recording": [1, 2, 3, 4],
}
SCHEMAS = {
    "genre": {"id": "BIGINT", "gid": "VARCHAR", "name": "VARCHAR"},
    "tag": {"id": "BIGINT", "name": "VARCHAR", "ref_count": "BIGINT"},
    "recording_tag": {"recording": "BIGINT", "tag": "BIGINT", "count": "BIGINT"},
    "artist_tag": {"artist": "BIGINT", "tag": "BIGINT", "count": "BIGINT"},
    "artist": {"id": "BIGINT", "gid": "VARCHAR", "name": "VARCHAR"},
    "artist_alias": {"id": "BIGINT", "artist": "BIGINT", "name": "VARCHAR"},
    "recording": {"id": "BIGINT", "gid": "VARCHAR", "name": "VARCHAR", "artist_credit": "BIGINT"},
}


def extract():
    DUMP.mkdir(parents=True, exist_ok=True)
    core = [t for t in ("genre", "artist", "artist_alias") if dump.stale(DUMP / t, ARCHIVE)]
    derived = [t for t in ("tag", "recording_tag", "artist_tag") if dump.stale(DUMP / t, DERIVED)]
    if dump.stale(DUMP / "recording", ARCHIVE):
        core.append("recording")
    if core:
        subprocess.run(
            ["tar", "-xjf", str(ARCHIVE), "-C", str(DUMP.parent)] + [f"mbdump/{t}" for t in core],
            check=True,
        )
        for t in core:
            dump.mark(DUMP / t, ARCHIVE)
    if derived:
        subprocess.run(
            ["tar", "-xjf", str(DERIVED), "-C", str(DUMP.parent)]
            + [f"mbdump/{t}" for t in derived],
            check=True,
        )
        for t in derived:
            dump.mark(DUMP / t, DERIVED)


def cut():
    SIMPLE.mkdir(parents=True, exist_ok=True)
    for t, fs in FIELDS.items():
        src = DUMP / t
        dst = SIMPLE / f"{t}.tsv"
        archive = DERIVED if t in ("tag", "recording_tag", "artist_tag") else ARCHIVE
        if not dump.stale(dst, archive):
            continue
        print("cut", t, flush=True)
        with dst.open("wb") as fh:
            subprocess.run(
                ["cut", "-f" + ",".join(str(x) for x in fs), str(src)], stdout=fh, check=True
            )
        dump.mark(dst, archive)


def build():
    extract()
    cut()
    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'")
    con.execute(f"SET temp_directory='{config.MB_DIR / 'tmp'}'")
    for t, s in SCHEMAS.items():
        cols = ", ".join(f"'{k}': '{v}'" for k, v in s.items())
        con.execute(
            f"CREATE TABLE {t} AS SELECT * FROM read_csv('{SIMPLE / (t + '.tsv')}',delim='\\t',header=false,quote='',escape='',nullstr='\\N',columns={{{cols}}})"
        )
    con.execute("""
    CREATE TABLE tag_genre AS
    SELECT t.id, lower(t.name) tag, g.name genre
    FROM tag t JOIN genre g ON lower(t.name)=lower(g.name)
    """)
    con.execute(f"""
    COPY (
      WITH ranked AS (
        SELECT r.gid mbid, tg.genre, rt.count,
               row_number() OVER (PARTITION BY r.gid ORDER BY rt.count DESC, tg.genre) rn
        FROM recording_tag rt
        JOIN tag_genre tg ON tg.id=rt.tag
        JOIN recording r ON r.id=rt.recording
      )
      SELECT mbid, list(genre) genres, sum(count) votes
      FROM ranked WHERE rn<=6 GROUP BY mbid
    ) TO '{MB / "recording_genres_full.parquet"}' (FORMAT PARQUET)
    """)
    con.execute(f"""
    COPY (
      WITH ranked AS (
        SELECT a.gid mbid, a.name artist, tg.genre, atag.count,
               row_number() OVER (PARTITION BY a.gid ORDER BY atag.count DESC, tg.genre) rn
        FROM artist_tag atag
        JOIN tag_genre tg ON tg.id=atag.tag
        JOIN artist a ON a.id=atag.artist
      )
      SELECT mbid, artist, list(genre) genres, sum(count) votes
      FROM ranked WHERE rn<=6 GROUP BY mbid,artist
    ) TO '{MB / "artist_genres_full.parquet"}' (FORMAT PARQUET)
    """)
    con.execute(f"""
    COPY (
      WITH ranked AS (
        SELECT aa.name artist, a.gid mbid, tg.genre, atag.count,
               row_number() OVER (PARTITION BY aa.name,a.gid ORDER BY atag.count DESC, tg.genre) rn
        FROM artist_tag atag
        JOIN tag_genre tg ON tg.id=atag.tag
        JOIN artist a ON a.id=atag.artist
        JOIN artist_alias aa ON aa.artist=a.id
      )
      SELECT artist, mbid, list(genre) genres, sum(count) votes
      FROM ranked WHERE rn<=6 GROUP BY artist,mbid
    ) TO '{MB / "artist_genres_alias_full.parquet"}' (FORMAT PARQUET)
    """)
    for f in ("recording_genres_full", "artist_genres_full", "artist_genres_alias_full"):
        print(
            f,
            con.execute(f"SELECT count(*) FROM read_parquet('{MB / (f + '.parquet')}')").fetchone()[
                0
            ],
            flush=True,
        )


if __name__ == "__main__":
    build()
