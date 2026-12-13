"""Build context groups: up to six prior plays plus the positive next track.

Negatives are deliberately *not* materialised. Mining them is the trainer's job:
in-batch sampling (each context scored against every positive in the batch) costs
nothing and avoids the candidate-only shortcut that hand-built negatives create,
and a listwise trainer can sample what it wants from ``tracks.parquet``.

Earlier revisions shipped 15 negatives per row, drawn uniformly over the distinct
tracks of a source and, for the hard types, chosen as the *farthest* tracks in
standardised AB space. Both decisions skewed the task: positives are
frequency-weighted while negatives were not, and the farthest-in-group negatives
were trivially separable. Artist/genre negative mining is gone.

This stage emits ids and metadata only. The per-track feature vectors live once,
in ``tracks.parquet``; the trainer joins them through ``ctx_pool``/``pos_pool``,
so nothing here has to decode 527 lowlevel columns.

Sequences are streamed in order and expanded one at a time. Holding every
transition as a dict (~5 GB at 7M rows, twice that after the radio merge) was
the only reason this stage needed a big machine; DuckDB sorts and spills, and
Python sees one sequence at a time.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import polars as pl

from data.common import config

SRC = config.FEATURES
OUT = config.CONTEXT
COLS = ("source", "sequence_id", "split", "position", "prev_id", "next_id")


def load():
    """The catalogue, keyed by id. Membership here is the only adjacency gate:
    ``tracks.parquet`` already contains exactly the tracks with lowlevel features."""
    tk = pl.read_parquet(
        SRC / "tracks.parquet", columns=["id", "artist", "title", "year", "genres"]
    )
    info = {}
    for r in tk.iter_rows(named=True):
        # a missing year is a metadata gap, not a reason to break the sequence
        if not r.get("artist") or not r.get("title"):
            continue
        info[r["id"]] = {
            "artist": r["artist"],
            "title": r["title"],
            "year": int(r["year"]) if r.get("year") is not None else None,
            "genres": [g for g in (r.get("genres") or []) if g],
        }
    return info


def _stream(path, batch: int = 200_000):
    """Transitions in sequence order, a batch at a time."""
    import duckdb

    config.TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET memory_limit='1GB'")
    con.execute("SET threads=2")
    con.execute(f"SET temp_directory='{config.TMP / 'duckdb_context'}'")
    cur = con.execute(
        f"""SELECT {", ".join(COLS)} FROM read_parquet('{path}')
            ORDER BY source, sequence_id, position"""
    )
    try:
        while True:
            rows = cur.fetchmany(batch)
            if not rows:
                break
            yield from (dict(zip(COLS, r)) for r in rows)
    finally:
        con.close()


def run(context=6, seed=42, src=None, out=None, chunk=20000):
    global SRC, OUT
    if src:
        SRC = Path(src)
    if out:
        OUT = Path(out)
    info = load()
    outdir = OUT / "parts"
    outdir.mkdir(parents=True, exist_ok=True)
    buffers = defaultdict(list)
    parts = defaultdict(list)
    part_no = defaultdict(int)

    def flush(split):
        rows = buffers[split]
        if not rows:
            return
        p = outdir / f"{split}-{part_no[split]:05d}.parquet"
        part_no[split] += 1
        pl.DataFrame(rows, infer_schema_length=None).write_parquet(p)
        parts[split].append(p)
        buffers[split] = []

    def expand(rows: list[dict]) -> None:
        rows.sort(key=lambda x: x["position"])
        source, seq, split = rows[0]["source"], rows[0]["sequence_id"], rows[0]["split"]
        tids = [rows[0]["prev_id"]] + [r["next_id"] for r in rows]
        for k in range(1, len(tids)):
            pos = tids[k]
            if pos not in info or tids[k - 1] not in info:
                continue
            ctx = []
            for j in range(k - 1, max(-1, k - 1 - context), -1):
                if tids[j] not in info:
                    break
                ctx.append(tids[j])
            ctx = ctx[::-1]
            if not ctx:
                continue
            buffers[split].append(
                {
                    "source": source,
                    "sequence_id": seq,
                    "split": split,
                    "ctx_ids": ctx,
                    "pos_id": pos,
                    "ctx_len": len(ctx),
                    "ctx_artist": [info[x]["artist"] for x in ctx],
                    "ctx_title": [info[x]["title"] for x in ctx],
                    "ctx_year": [info[x]["year"] for x in ctx],
                    "ctx_genres": [info[x]["genres"] for x in ctx],
                    "pos_artist": info[pos]["artist"],
                    "pos_title": info[pos]["title"],
                    "pos_year": info[pos]["year"],
                    "pos_genres": info[pos]["genres"],
                }
            )
            if len(buffers[split]) >= chunk:
                flush(split)

    pending: list[dict] = []
    for r in _stream(SRC / "transitions.parquet"):
        if pending and (r["source"], r["sequence_id"]) != (
            pending[0]["source"],
            pending[0]["sequence_id"],
        ):
            expand(pending)
            pending = []
        pending.append(r)
    if pending:
        expand(pending)

    for s in list(buffers):
        flush(s)
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        ps = parts.get(split, [])
        if ps:
            pl.scan_parquet([str(p) for p in ps]).sink_parquet(OUT / f"{split}.parquet")
            for p in ps:
                p.unlink()
            n = pl.scan_parquet(OUT / f"{split}.parquet").select(pl.len()).collect().item()
            print(split, n, flush=True)
            f = pl.scan_parquet(OUT / f"{split}.parquet").collect()
            print(f.group_by("source").agg(pl.len().alias("n")).sort("source"), flush=True)
    print("context rows written to", OUT, flush=True)


if __name__ == "__main__":
    run()
