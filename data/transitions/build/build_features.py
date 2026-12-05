"""Join AcousticBrainz features and collapse the assembled plays to recordings.

The output of this stage is the dataset: one row per recording, carrying both AB
levels, plus the transitions between recordings. ``output/`` keeps the per-play
rows it was assembled from.
"""

from __future__ import annotations

import os
import zlib
from collections import defaultdict

import polars as pl

from data.common import config

SRC = config.DATASET
OUT = config.FEATURES
HL = config.AB_DIR / "highlevel_full.parquet"
LL = config.LOWLEVEL
# How many consecutive tracks without features a *training* run may step over
# instead of breaking. Validation and test always use 0: a hole is an artefact
# of AcousticBrainz coverage, never something a deployed ranker sees.
MAX_MISSING = int(os.environ.get("SPICA_MAX_MISSING", "0"))


def split_for(source, seq):
    h = zlib.crc32(f"{source}|{seq}".encode()) % 10
    return "train" if h < 7 else ("val" if h < 9 else "test")


def load_highlevel():
    f = pl.read_parquet(HL)
    cols = [c for c in f.columns if c.startswith("hl_")]
    h = {r["mbid"]: tuple(r[c] for c in cols) for r in f.iter_rows(named=True)}
    return cols, h


def recording_id(source: str, mbid: str) -> str:
    """The catalogue's key: a recording within a source.

    Ingest keyed a track by its play id whenever KEXP had no recording_id at
    fetch time (73% of plays), and MBID resolution happened afterwards, so one
    recording can be spread over hundreds of rows. They are the same candidate:
    same mbid means the same feature vector, so no model can tell them apart.
    """
    return f"{source}:{mbid}"


def collapse(tk2: pl.DataFrame) -> pl.DataFrame:
    """One row per (source, recording), deterministically the lowest play id."""
    tk2 = tk2.sort(["source", "mbid", "id"]).with_columns(
        pl.format("{}:{}", pl.col("source"), pl.col("mbid")).alias("id")
    )
    return tk2.unique(subset=["source", "mbid"], keep="first", maintain_order=True)


def attach_lowlevel(tk3: pl.DataFrame, path) -> int:
    """Join the 527 numeric lowlevel descriptors, prefixed ll_ to match hl_."""
    names = [n for n in pl.scan_parquet(LL).collect_schema().names() if n != "mbid"]
    if len(names) != config.LOWLEVEL_DIM:
        raise SystemExit(f"{LL} has {len(names)} lowlevel columns, config expects "
                         f"{config.LOWLEVEL_DIM}")
    renamed = {n: f"ll_{n}" for n in names}
    (tk3.lazy()
        .join(pl.scan_parquet(LL).rename(renamed), on="mbid", how="left")
        .sink_parquet(path))
    missing = pl.scan_parquet(path).select(
        pl.col(f"ll_{names[0]}").is_null().sum()
    ).collect().item()
    return int(missing)


def run():
    tr = pl.read_parquet(SRC / "transitions.parquet")
    tk = pl.read_parquet(SRC / "tracks.parquet")
    tmap = {r["id"]: r for r in tk.iter_rows(named=True)}
    cols, hl = load_highlevel()
    print("highlevel MBIDs", len(hl), "features", len(cols), flush=True)
    byseq = defaultdict(list)
    for r in tr.iter_rows(named=True):
        byseq[(r["source"], r["sequence_id"])].append(r)
    out = []
    used = set()
    for (source, seq), rows in byseq.items():
        rows.sort(key=lambda x: x["position"])
        ids = [rows[0]["prev_id"]] + [r["next_id"] for r in rows]
        run = []
        run_no = 0
        # the split belongs to the sequence, not to a run: it must not depend on
        # how many holes a build happens to step over
        split = split_for(source, seq)
        max_missing = MAX_MISSING if split == "train" else 0

        def flush():
            nonlocal run_no
            if len(run) < 2:
                return
            run_no += 1
            sid = f"{seq}:{run_no}"
            for i in range(1, len(run)):
                a, b = run[i - 1], run[i]
                out.append(
                    {
                        "source": source,
                        "sequence_id": sid,
                        "position": i,
                        "prev_id": a,
                        "next_id": b,
                        "same_artist": tmap[a]["artist"].strip().lower()
                        == tmap[b]["artist"].strip().lower(),
                        "split": split,
                    }
                )
                used.add(a)
                used.add(b)

        missing = 0
        for tid in ids:
            m = tmap.get(tid)
            ok = bool(m and m["mbid"] and m["mbid"] in hl)
            if not ok:
                missing += 1
                if missing > max_missing:
                    flush()
                    run = []
                    missing = 0
                continue
            missing = 0
            run.append(tid)
        flush()
    tr2 = pl.DataFrame(out, infer_schema_length=None).sort(["source", "sequence_id", "position"])
    c = tr2.with_columns(
        pl.col("prev_id").shift(-1).over("sequence_id").alias("_np"),
        pl.col("position").shift(-1).over("sequence_id").alias("_npos"),
    )
    bad = c.filter(
        (pl.col("_np").is_not_null() & (pl.col("_np") != pl.col("next_id")))
        | (pl.col("_npos").is_not_null() & (pl.col("_npos") != pl.col("position") + 1))
    )
    print("chain violations", bad.height, flush=True)
    if bad.height:
        tr2 = tr2.join(bad.select("sequence_id").unique(), on="sequence_id", how="anti")
    rows = []
    for tid in used:
        m = tmap[tid]
        vals = hl[m["mbid"]]
        d = {
            "id": tid,
            "source": m["source"],
            "artist": m["artist"],
            "title": m["title"],
            "album": m["album"],
            "year": m["year"],
            "mbid": m["mbid"],
            "genres": m.get("genres") or [],
        }
        d.update(dict(zip(cols, vals)))
        rows.append(d)
    tk2 = pl.DataFrame(rows, infer_schema_length=None)

    # Collapse plays onto recordings before anything else reads the ids.
    play_to_recording = {
        pid: recording_id(src, mb)
        for pid, src, mb in zip(
            tk2["id"].to_list(), tk2["source"].to_list(), tk2["mbid"].to_list()
        )
    }
    tr2 = tr2.with_columns(
        pl.col(c).replace_strict(play_to_recording, default=pl.col(c)).alias(c)
        for c in ("prev_id", "next_id")
    )
    plays = tk2.height
    tk3 = collapse(tk2)

    OUT.mkdir(parents=True, exist_ok=True)
    tr2.write_parquet(OUT / "transitions.parquet")
    missing = attach_lowlevel(tk3, OUT / "tracks.parquet")
    print(f"collapsed {plays:,} plays into {tk3.height:,} recordings", flush=True)
    print(f"tracks {tk3.height:,} rows, {len(tk3.columns) + config.LOWLEVEL_DIM} columns, "
          f"lowlevel missing {missing:,}", flush=True)
    print("transitions", tr2.height, flush=True)
    print(tr2.group_by("source").agg(pl.len().alias("n")).sort("source"), flush=True)
    print(tr2.group_by("split").agg(pl.len().alias("n")).sort("split"), flush=True)
    print(tk3.group_by("source").agg(pl.len().alias("n")).sort("source"), flush=True)


if __name__ == "__main__":
    run()
