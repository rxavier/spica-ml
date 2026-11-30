"""Build the combined KEXP + Deezer + The Current source-keyed dataset."""

from __future__ import annotations

import sqlite3
from collections import defaultdict

import polars as pl

from .. import config
from ..common import genres_for, k, split_hash

OUT = config.FINAL_DATASET


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    tracks = {}
    trans = []
    # KEXP
    c = sqlite3.connect(f"file:{config.KEXP_DB}?mode=ro", uri=True)
    c.row_factory = sqlite3.Row
    rows = c.execute(
        "select id,airdate,airdate_ts,show_id,song,artist,album,recording_id,release_date,artist_ids from plays where is_music=1 and song is not null and artist is not null order by show_id,airdate_ts"
    ).fetchall()
    seq = []
    last_show = None
    last_ts = None
    run_no = 0

    def flush_kexp(run, run_no):
        if len(run) < 2:
            return
        seqid = f"kexp:{run[0]['show_id']}:{run_no}"
        for i in range(1, len(run)):
            a, b = run[i - 1], run[i]
            trans.append(
                {
                    "source": "kexp",
                    "sequence_id": seqid,
                    "position": i,
                    "prev_id": a["_key"],
                    "next_id": b["_key"],
                    "same_artist": k(a["artist"]) == k(b["artist"]),
                    "split": b["_split"],
                }
            )

    for r in rows:
        if r["show_id"] != last_show or (last_ts and r["airdate_ts"] - last_ts > 900):
            flush_kexp(seq, run_no)
            run_no += 1
            seq = []
        key = f"kexp:{r['recording_id']}" if r["recording_id"] else f"kexp:play:{r['id']}"
        yr = int(r["release_date"][:4]) if (r["release_date"] or "")[:4].isdigit() else None
        sp = "test" if yr and yr >= 2025 else ("val" if yr == 2024 else "train")
        gs, how = genres_for(r["artist"], r["recording_id"], r["artist_ids"])
        tracks[key] = {
            "id": key,
            "source": "kexp",
            "artist": r["artist"],
            "title": r["song"],
            "album": r["album"],
            "year": yr,
            "mbid": r["recording_id"],
            "isrc": None,
            "genres": gs,
            "genre_source": how,
        }
        seq.append(
            {
                "_key": key,
                "artist": r["artist"],
                "_split": sp,
                "airdate_ts": r["airdate_ts"],
                "show_id": r["show_id"],
            }
        )
        last_show, last_ts = r["show_id"], r["airdate_ts"]
    flush_kexp(seq, run_no)
    # Deezer only
    rows = (
        pl.read_parquet(config.DEEZER_DIR / "tracks.parquet")
        .sort(["playlist_id", "position"])
        .iter_rows(named=True)
    )
    bypl = defaultdict(list)
    for r in rows:
        bypl[r["playlist_id"]].append(r)
    for pid, items in bypl.items():
        src = "deezer"
        seqid = f"{src}:{pid}"
        sp = split_hash(pid)
        run = []
        for r in items:
            if not r["artist"] or not r["title"]:
                run = []
                continue
            keyid = r["source_track_id"] or r["isrc"] or r["mbid"] or f"{pid}:{r['position']}"
            key = f"{src}:{keyid}"
            gs, how = genres_for(r["artist"], r["mbid"], None)
            tracks.setdefault(
                key,
                {
                    "id": key,
                    "source": src,
                    "artist": r["artist"],
                    "title": r["title"],
                    "album": r["album"],
                    "year": None,
                    "mbid": r["mbid"],
                    "isrc": r["isrc"],
                    "genres": gs,
                    "genre_source": how,
                },
            )
            run.append({"_key": key, "artist": r["artist"]})
        for i in range(1, len(run)):
            a, b = run[i - 1], run[i]
            trans.append(
                {
                    "source": src,
                    "sequence_id": seqid,
                    "position": i,
                    "prev_id": a["_key"],
                    "next_id": b["_key"],
                    "same_artist": k(a["artist"]) == k(b["artist"]),
                    "split": sp,
                }
            )
    # The Current
    ct = pl.read_parquet(config.THECURRENT_DIR / "transitions.parquet")
    ck = pl.read_parquet(config.THECURRENT_DIR / "tracks.parquet")
    for r in ck.iter_rows(named=True):
        gs, how = genres_for(r["artist"], r["mbid"], None)
        tracks[r["id"]] = {
            "id": r["id"],
            "source": "thecurrent",
            "artist": r["artist"],
            "title": r["title"],
            "album": r["album"],
            "year": r.get("year"),
            "mbid": r["mbid"],
            "isrc": None,
            "genres": gs,
            "genre_source": how,
        }
    for r in ct.iter_rows(named=True):
        trans.append(
            {
                "source": "thecurrent",
                "sequence_id": r["sequence_id"],
                "position": r["position"],
                "prev_id": r["prev_id"],
                "next_id": r["next_id"],
                "same_artist": r["same_artist"],
                "split": r["split"],
            }
        )
    tr = pl.DataFrame(trans, infer_schema_length=None)
    tk = pl.DataFrame(list(tracks.values()), infer_schema_length=None)
    tr = tr.sort(["source", "sequence_id", "position"])
    chk = tr.with_columns(pl.col("prev_id").shift(-1).over("sequence_id").alias("_np"))
    bad = chk.filter(pl.col("_np").is_not_null() & (pl.col("_np") != pl.col("next_id")))
    print("chain violations", bad.height, flush=True)
    if bad.height:
        tr = tr.join(bad.select("sequence_id").unique(), on="sequence_id", how="anti")
    tr.write_parquet(OUT / "transitions.parquet")
    tk.write_parquet(OUT / "tracks.parquet")
    print("transitions", tr.height, flush=True)
    print(tr.group_by("source").agg(pl.len().alias("n")).sort("source"), flush=True)
    print("tracks", tk.height, flush=True)
    print(tk.group_by("source").agg(pl.len().alias("n")).sort("source"), flush=True)
    print(
        tr.group_by(["source", "split"]).agg(pl.len().alias("n")).sort(["source", "split"]),
        flush=True,
    )


if __name__ == "__main__":
    run()
