"""Directed mbid -> mbid edge list for the ID teacher model.

The teacher is an ID-only co-occurrence model: it sees every assembled
transition, including the ones the feature gate throws away (a content model
needs AB features on both ends; an ID model needs neither). Its job is to learn
the sequential/coherence structure of real programming - what follows what,
across genre, texture, era and scene - and then teach that structure to the
content encoder by distillation.

Edges come from the assembled output tree (``output/transitions.parquet``),
whose ids are joined to recording MBIDs through ``tracks_resolved.parquet``.
Self-transitions are dropped (a station repeating one recording says nothing
about what follows). The output keeps a count per directed pair so the PMI
stage can weight repeats without re-reading the raw graph.

    python -m train.ranker.teacher_edges

Memory: DuckDB is capped and spills to ``$SPICA_WORK/teacher/tmp``; the join
builds a ~4M-row id table and streams the 7.45M-edge scan through it.
"""

from __future__ import annotations

import os
from pathlib import Path

import duckdb

from . import config

OUT = Path(config.WORK) / "teacher" / "edges.parquet"
SPILL = Path(config.WORK) / "teacher" / "tmp"
# The assembled output tree. SPICA_RAW is the published HF layout (context +
# features only), so the local pipeline output has its own variable; the data
# package is a separate uv project and cannot be imported here.
OUTPUT = Path(
    os.environ.get("SPICA_OUTPUT", Path(__file__).resolve().parents[2] / "data" / "data" / "output")
)
TRANSITIONS = OUTPUT / "transitions.parquet"
RESOLVED = OUTPUT / "tracks_resolved.parquet"


def run(memory: str = "4GB", threads: int = 2) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    SPILL.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory}'")
    con.execute(f"SET threads={threads}")
    con.execute(f"SET temp_directory='{SPILL}'")

    con.execute(f"""
    CREATE TABLE resolved AS
    SELECT id, mbid FROM read_parquet('{RESOLVED}')
    WHERE mbid IS NOT NULL AND mbid <> ''
    """)
    print("resolved ids", con.execute("SELECT count(*) FROM resolved").fetchone()[0], flush=True)

    con.execute(f"""
    COPY (
      SELECT a.mbid AS mbid_a, b.mbid AS mbid_b, count(*) AS n
      FROM read_parquet('{TRANSITIONS}') t
      JOIN resolved a ON a.id = t.prev_id
      JOIN resolved b ON b.id = t.next_id
      WHERE a.mbid <> b.mbid
      GROUP BY 1, 2
    ) TO '{OUT}' (FORMAT PARQUET)
    """)

    edges, weight, nodes = con.execute(f"""
    SELECT (SELECT count(*) FROM read_parquet('{OUT}')),
           (SELECT sum(n) FROM read_parquet('{OUT}')),
           (SELECT count(*) FROM (
              SELECT mbid_a AS mbid FROM read_parquet('{OUT}')
              UNION SELECT mbid_b FROM read_parquet('{OUT}')))
    """).fetchone()
    print(
        f"edges {edges:,} distinct pairs ({weight:,} directed transitions) over "
        f"{nodes:,} mbids -> {OUT}",
        flush=True,
    )


if __name__ == "__main__":
    run()
