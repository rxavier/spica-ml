"""Join AcousticBrainz features and collapse the assembled plays to recordings.

The output of this stage is the dataset: one row per recording, carrying the
lowlevel vector and the ranker's vector means, plus the transitions between
recordings. ``output/`` keeps the per-play rows it was assembled from.

A track survives only if it has a **lowlevel** vector: that is the surface the
model consumes (377 of the 527 dims after dropping undefined columns). The 71
highlevel classifiers are not part of this dataset at all -- they were model
input until `v9-nohl`, and negative mining that used them has been removed.

No holes are allowed: a track without features breaks the run. (The old
`SPICA_MAX_MISSING` experiment was measured at -7.6% and is gone.)

Run-breaking is done in DuckDB, not in Python. The previous implementation held
every transition as a dict (~10 GB at 7M rows); the new one streams, spills to
`temp_directory`, and never materialises the plays.
"""

from __future__ import annotations

import zlib

import polars as pl

from data.common import config

SRC = config.DATASET
OUT = config.FEATURES
LL = config.LOWLEVEL
VEC = config.VECTORS
# The vector block the ranker reads. Kept in the catalogue so the model input is
# one table; the rest of lowlevel_vectors.parquet stays available beside it.
# Mirror of VECTOR_PREFIXES/VECTOR_DIMS in train/ranker/data/prepare.py: the data
# and train projects must not import each other, so change BOTH together.
VECTOR_NAMES = tuple(
    f"{group}_{i:02d}"
    for group, n in (
        ("mfcc", 13),
        ("gfcc", 13),
        ("barkbands", 27),
        ("erbbands", 40),
        ("melbands", 40),
    )
    for i in range(n)
)


def split_for(source, seq):
    h = zlib.crc32(f"{source}|{seq}".encode()) % 10
    return "train" if h < 7 else ("val" if h < 9 else "test")


def recording_id(source, seq):
    return f"{source}:{seq}"


def attach_lowlevel(con, src, path) -> int:
    """Join the 527 numeric lowlevel descriptors, prefixed ll_.

    Done in DuckDB rather than polars: at ~950k catalogue rows the 527-column
    join is the largest allocation in the build, and DuckDB spills to
    `temp_directory` instead of dying.
    """
    names = [n for n in pl.scan_parquet(LL).collect_schema().names() if n != "mbid"]
    if len(names) != config.LOWLEVEL_DIM:
        raise SystemExit(
            f"{LL} has {len(names)} lowlevel columns, config expects {config.LOWLEVEL_DIM}"
        )
    cols = ", ".join(f'll."{n}" AS ll_{n}' for n in names)
    # Narrow the right side to the MBIDs the catalogue actually has before the
    # join: the AB table is bigger than the corpus, and the 527-column hash
    # table is what sets the memory floor here.
    con.execute(
        f"""COPY (SELECT t.*, {cols} FROM read_parquet('{src}') t
                LEFT JOIN (
                    SELECT ll.* FROM read_parquet('{LL}') ll
                    SEMI JOIN (SELECT DISTINCT mbid FROM read_parquet('{src}')) w USING (mbid)
                ) ll USING (mbid))
            TO '{path}' (FORMAT PARQUET)"""
    )
    return con.execute(
        f"SELECT count(*) FILTER (WHERE ll_{names[0]} IS NULL) FROM read_parquet('{path}')"
    ).fetchone()[0]


def attach_vectors(con, src, path) -> int:
    """Join the ranker's 133 vector means onto the lowlevel catalogue, by MBID.

    A track without them is kept: the trainer zeroes a missing block and flags
    it, which is what it was trained to expect for a recording AB never saw.
    Reads ``src`` because the lowlevel join has already written the catalogue.
    """
    cols = ", ".join(f'v."{n}"' for n in VECTOR_NAMES)
    con.execute(
        f"""COPY (SELECT t.*, {cols} FROM read_parquet('{src}') t
                LEFT JOIN (
                    SELECT v.* FROM read_parquet('{VEC}') v
                    SEMI JOIN (SELECT DISTINCT mbid FROM read_parquet('{src}')) w USING (mbid)
                ) v USING (mbid))
            TO '{path}' (FORMAT PARQUET)"""
    )
    return con.execute(
        f"SELECT count(*) FILTER (WHERE {VECTOR_NAMES[0]} IS NULL) FROM read_parquet('{path}')"
    ).fetchone()[0]


def run(memory_limit: str = "2GB", threads: int = 2):
    import duckdb

    config.TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")
    con.execute(f"SET temp_directory='{config.TMP / 'duckdb_features'}'")
    con.execute("SET preserve_insertion_order=false")

    con.execute(
        f"CREATE TEMP TABLE tr AS SELECT source, sequence_id, position, "
        f"prev_id, next_id FROM read_parquet('{SRC / 'transitions.parquet'}')"
    )
    # One row per id: the assembled tracks table is keyed by source+artist+title,
    # but a merge that duplicated a station (thenorth, before it was added to
    # GAP) left duplicate ids and the join in step 1 fanned them out. Keep the
    # row that has an MBID; a clean merge has nothing to drop here.
    con.execute(
        f"""CREATE TEMP TABLE tk AS
            SELECT id, source, artist, title, album, year, mbid, genres FROM (
              SELECT *, row_number() OVER (
                PARTITION BY id ORDER BY (mbid IS NULL), year DESC NULLS LAST
              ) AS rn
              FROM read_parquet('{SRC / "tracks.parquet"}')
            ) WHERE rn = 1"""
    )
    con.execute(f"CREATE TEMP TABLE ll AS SELECT DISTINCT mbid FROM read_parquet('{LL}')")

    # 1. one row per position in a sequence: prev_id of the first row, then every
    #    next_id. A track is usable only if it exists and its mbid has features.
    #    Positions start at 1 and are unique within a sequence (every source).
    con.execute("""
    CREATE TEMP TABLE ok_ids AS
    SELECT s.source, s.sequence_id, s.idx, s.id, coalesce(t.ok, false) AS ok, t.artist
    FROM (
      SELECT source, sequence_id, 0::BIGINT AS idx, prev_id AS id FROM tr
      WHERE position = 1
      UNION ALL
      SELECT source, sequence_id, position AS idx, next_id AS id FROM tr
    ) s
    LEFT JOIN (
      SELECT t.id, t.artist, (ll.mbid IS NOT NULL) AS ok
      FROM tk t LEFT JOIN ll USING (mbid)
    ) t ON t.id = s.id
    """)

    # 2. a run ends at every unusable track; run_id counts breaks per sequence
    con.execute("""
    CREATE TEMP TABLE runs AS
    SELECT *,
           sum(CASE WHEN ok THEN 0 ELSE 1 END)
             OVER (PARTITION BY source, sequence_id ORDER BY idx) AS run_id
    FROM ok_ids
    """)

    # 3. adjacent usable pairs inside a run
    con.execute("""
    CREATE TEMP TABLE pairs AS
    SELECT source, sequence_id, run_id, idx AS prev_idx, id AS prev_id,
           artist AS prev_artist, row_number() OVER w AS rn,
           lead(id) OVER w AS next_id,
           lead(artist) OVER w AS next_artist,
           lead(idx)  OVER w AS next_idx
    FROM runs WHERE ok
    WINDOW w AS (PARTITION BY source, sequence_id, run_id ORDER BY idx)
    """)

    # 4. runs are numbered only when they emit at least one pair, in order
    con.execute("""
    CREATE TEMP TABLE run_no AS
    SELECT source, sequence_id, run_id,
           row_number() OVER (PARTITION BY source, sequence_id ORDER BY run_id) AS run_no
    FROM (SELECT DISTINCT source, sequence_id, run_id FROM pairs WHERE next_id IS NOT NULL)
    """)

    # 5. the split belongs to the sequence, not the run
    seqs = con.execute("SELECT DISTINCT source, sequence_id FROM tr").fetchall()
    con.execute("CREATE TEMP TABLE split (source VARCHAR, sequence_id VARCHAR, split VARCHAR)")
    con.executemany("INSERT INTO split VALUES (?,?,?)", [(s, q, split_for(s, q)) for s, q in seqs])

    con.execute("""
    CREATE TEMP TABLE tr_final AS
    SELECT p.source,
           p.sequence_id || ':' || CAST(r.run_no AS VARCHAR) AS sequence_id,
           CAST(p.rn AS BIGINT) AS position,
           p.prev_id, p.next_id,
           lower(trim(coalesce(p.prev_artist, ''))) = lower(trim(coalesce(p.next_artist, '')))
             AS same_artist,
           s.split
    FROM pairs p
    JOIN run_no r USING (source, sequence_id, run_id)
    JOIN split s USING (source, sequence_id)
    WHERE p.next_id IS NOT NULL
    """)

    # 6. used plays -> catalogue rows; one row per (source, recording), the
    #    lowest play id wins, and the id becomes "<source>:<mbid>"
    con.execute("""
    CREATE TEMP TABLE plays AS
    SELECT t.* FROM tk t
    SEMI JOIN (SELECT DISTINCT id FROM (
        SELECT prev_id AS id FROM tr_final UNION ALL SELECT next_id FROM tr_final)) u
      ON u.id = t.id
    """)
    con.execute("""
    CREATE TEMP TABLE rec AS
    SELECT * EXCLUDE (rn) FROM (
      SELECT source, source || ':' || mbid AS id, artist, title, album, year, mbid, genres,
             row_number() OVER (PARTITION BY source, mbid ORDER BY id) AS rn
      FROM plays)
    WHERE rn = 1
    """)

    # 7. rewrite transitions to recording ids
    con.execute("""
    CREATE TEMP TABLE pid_map AS SELECT id AS play_id, source || ':' || mbid AS rec_id FROM plays
    """)
    con.execute("""
    CREATE TEMP TABLE tr_out AS
    SELECT f.source, f.sequence_id, f.position,
           coalesce(mp.rec_id, f.prev_id) AS prev_id,
           coalesce(mn.rec_id, f.next_id) AS next_id,
           f.same_artist, f.split
    FROM tr_final f
    LEFT JOIN pid_map mp ON mp.play_id = f.prev_id
    LEFT JOIN pid_map mn ON mn.play_id = f.next_id
    """)

    OUT.mkdir(parents=True, exist_ok=True)
    con.execute(f"""COPY (SELECT * FROM tr_out ORDER BY source, sequence_id, position)
                    TO '{OUT / "transitions.parquet"}' (FORMAT PARQUET)""")

    # Round-trip the catalogue through parquet rather than Arrow: polars reads
    # that directly, and the data venv does not carry pyarrow for one conversion.
    rec_tmp = OUT / "tracks.rec.tmp.parquet"
    con.execute(f"""COPY (SELECT * FROM rec) TO '{rec_tmp}' (FORMAT PARQUET)""")
    plays_n = con.execute("SELECT count(*) FROM plays").fetchone()[0]
    tr_n, _, _ = con.execute(
        "SELECT count(*), count(DISTINCT source), count(DISTINCT sequence_id) FROM tr_out"
    ).fetchone()

    tk3 = pl.read_parquet(rec_tmp)
    tmp = OUT / "tracks.lowlevel.tmp.parquet"
    missing = attach_lowlevel(con, rec_tmp, tmp)
    missing_vec = attach_vectors(con, tmp, OUT / "tracks.parquet")
    rec_tmp.unlink()
    tmp.unlink()
    con.close()
    print(f"collapsed {plays_n:,} plays into {tk3.height:,} recordings", flush=True)
    print(
        f"tracks {tk3.height:,} rows, "
        f"{len(tk3.columns) + config.LOWLEVEL_DIM + len(VECTOR_NAMES)} columns, "
        f"lowlevel missing {missing:,}, vectors missing {missing_vec:,}",
        flush=True,
    )
    print("transitions", tr_n, flush=True)
    print(tk3.group_by("source").agg(pl.len().alias("n")).sort("source"), flush=True)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Join AB features, collapse to recordings.")
    ap.add_argument(
        "--memory-limit",
        default="2GB",
        help="DuckDB budget; the 527-column join needs ~2GB at a "
        "million-row catalogue and spills beyond it",
    )
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    run(args.memory_limit, args.threads)


if __name__ == "__main__":
    main()
