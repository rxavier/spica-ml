"""Build the MSD training table: MBID, 377 low-level features, 13 vibe axes.

Runs on the server, where the MSD dump and the AcousticBrainz cache live:

    python -m data.tags.build_msd --meta prep/meta.json --tracks tracks.parquet \
        --out /tmp/opencode/msd_tags.npz

Funnel: MSD names -> recording MBID through the MusicBrainz name index (the same
join resolve_mbids.py uses), keep the recordings that already have low-level
features cached, then attach the Last.fm tags. Targets are soft: the max tag
weight on an axis over 100. Absence is a negative for MSD because it can express
every axis.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from .axes import AXES, MSD_INDEX


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--msd", default="/media/spica-cache/msd")
    ap.add_argument("--ab", default="/media/spica-cache/ab")
    ap.add_argument("--meta", required=True, help="prep meta.json (feature schema)")
    ap.add_argument("--tracks", required=True, help="assembled tracks.parquet")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text())
    cols = [c[3:] for c in meta["lowlevel"]["columns"]]     # ll_lowlevel_x -> lowlevel_x
    mean = np.asarray(meta["lowlevel_mean"], dtype=np.float32)
    std = np.asarray(meta["lowlevel_std"], dtype=np.float32)

    # --- names -> MBID, corpus route (names the genre pipeline already resolved)
    con = duckdb.connect()
    con.execute("SET threads=4")
    con.execute("SET memory_limit='10GB'")
    con.execute("SET temp_directory='/tmp/opencode/duck_tmp'")

    songs = pl.read_database(
        "select track_id, artist_name, title, artist_id from songs",
        sqlite3.connect(f"{args.msd}/track_metadata.db"),
    ).with_columns([
        pl.col("artist_name").str.to_lowercase().str.replace_all(r"[^a-z0-9]+", " ").alias("akey"),
        pl.col("title").str.to_lowercase().str.replace_all(r"[^a-z0-9]+", " ").alias("tkey"),
    ]).select(["track_id", "artist_id", "akey", "tkey"])
    songs.write_parquet("/tmp/opencode/msd_keys.parquet")

    tr = (pl.scan_parquet(args.tracks).select(["artist", "title", "mbid"]).collect()
          .filter(pl.col("mbid") != "")
          .with_columns([
              pl.col("artist").str.to_lowercase().str.replace_all(r"[^a-z0-9]+", " ").alias("akey"),
              pl.col("title").str.to_lowercase().str.replace_all(r"[^a-z0-9]+", " ").alias("tkey"),
          ]).select(["mbid", "akey", "tkey"]))
    tr.write_parquet("/tmp/opencode/corpus_keys.parquet")

    rows0 = con.execute("""
        SELECT DISTINCT m.track_id AS tid, c.mbid, m.artist_id
        FROM read_parquet('/tmp/opencode/corpus_keys.parquet') c
        JOIN read_parquet('/tmp/opencode/msd_keys.parquet') m USING (akey, tkey)
        WHERE c.mbid IN (SELECT mbid FROM read_parquet(?))
    """, [f"{args.ab}/lowlevel_numeric.parquet"]).fetchall()
    TID = [r[0] for r in rows0]
    MBID = [r[1] for r in rows0]
    AID = [r[2] for r in rows0]
    print(f"rows: {len(TID):,}  tids: {len(set(TID)):,}", flush=True)

    # --- tags -> axis targets, per tid
    db = sqlite3.connect(f"{args.msd}/lastfm_tags.db")
    tids = sorted(set(TID))
    db.execute("create temp table m (tid text primary key)")
    db.executemany("insert or ignore into m values (?)", ((t,) for t in tids))
    db.commit()
    rows = db.execute("""
        SELECT tids.tid, tags.tag, tt.val FROM tid_tag tt
        JOIN tids ON tids.rowid = tt.tid + 1
        JOIN tags ON tags.rowid = tt.tag + 1
        JOIN m ON m.tid = tids.tid
    """).fetchall()
    print(f"tag instances: {len(rows):,}", flush=True)

    best: dict[str, dict[str, float]] = {}
    for tid, tag, val in rows:
        ax = MSD_INDEX.get(tag.lower())
        if ax is not None:
            d = best.setdefault(tid, {})
            if val > d.get(ax, -1):
                d[ax] = float(val)

    # --- one row per recording; duplicate names take the elementwise max
    K = len(AXES)
    order: list[str] = []
    pos: dict[str, int] = {}
    Yl: list[np.ndarray] = []
    artists: dict[str, str] = {}
    for tid, mbid, aid in zip(TID, MBID, AID):
        j = pos.get(mbid)
        row = np.zeros(K, dtype=np.float32)
        for ax, val in best.get(tid, {}).items():
            row[AXES.index(ax)] = min(val / 100.0, 1.0)
        if j is None:
            pos[mbid] = len(order)
            order.append(mbid)
            Yl.append(row)
            artists[mbid] = str(aid)
        else:
            np.maximum(Yl[j], row, out=Yl[j])

    Y = np.stack(Yl) if Yl else np.zeros((0, K), np.float32)
    M = np.ones_like(Y)                      # MSD speaks to every axis
    n = len(order)
    labelled = int((Y.max(1) > 0).sum()) if n else 0
    print(f"recordings: {n:,}  with >=1 axis: {labelled:,} ({labelled / max(n, 1):.1%})",
          flush=True)

    # --- features, in the same order
    ll = (pl.scan_parquet(f"{args.ab}/lowlevel_numeric.parquet")
          .filter(pl.col("mbid").is_in(order))
          .select(["mbid"] + cols).collect())
    missing = [c for c in cols if c not in ll.columns]
    if missing:
        raise SystemExit(f"missing low-level columns: {missing[:5]}")
    ll_rows = ll.select(cols).to_numpy().astype(np.float32)
    idx = {m: i for i, m in enumerate(ll["mbid"].to_list())}
    # keep_y indexes the label rows; x_row indexes the feature rows. They are
    # different permutations, so they must not share an index array.
    keep_y = [i for i, m in enumerate(order) if m in idx]
    order = [order[i] for i in keep_y]
    Y = Y[keep_y]
    M = M[keep_y]
    X = ll_rows[[idx[m] for m in order]]
    X = np.clip((X - mean) / std, -10.0, 10.0)
    X = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)
    print(f"wrote X {X.shape} Y {Y.shape}", flush=True)

    np.savez_compressed(
        args.out, X=X, Y=Y, M=M,
        artist=np.array([artists[m] for m in order]),
        source=np.array(["msd"] * len(order)),
        mbid=np.array(order),
        axes=np.array(AXES),
    )
    print("->", args.out)


if __name__ == "__main__":
    main()
