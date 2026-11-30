"""The final dataset: transitions + tracks.

One row per real transition across every source; one row per recording MBID for
metadata and the shared features. Contexts (N previous + next) are derived by
build_context, not stored in the published dataset.
"""

from __future__ import annotations

import argparse
import math
import re
import sqlite3
import zlib
from collections import defaultdict
from pathlib import Path

import polars as pl

from . import config

OUT = config.ROOT / "data" / "final"
MOODS = ["mood_aggressive", "mood_happy", "mood_sad", "mood_relaxed",
         "mood_party", "mood_acoustic", "mood_electronic"]
MAJOR = {"B": 1, "F#": 2, "Gb": 2, "Db": 3, "C#": 3, "Ab": 4, "G#": 4, "Eb": 5,
         "D#": 5, "Bb": 6, "A#": 6, "F": 7, "C": 8, "G": 9, "D": 10, "A": 11, "E": 12}
MINOR = {"Ab": 1, "G#": 1, "Eb": 2, "D#": 2, "Bb": 3, "A#": 3, "F": 4, "C": 5,
         "G": 6, "D": 7, "A": 8, "E": 9, "B": 10, "F#": 11, "Gb": 11, "Db": 12, "C#": 12}


def _artist_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _camelot(key, scale):
    if not key:
        return None
    return (MAJOR if (scale or "").lower().startswith("maj") else MINOR).get(key)


def _kexp_split(ts: float, show) -> str:
    if ts >= 1640995200:  # 2022-01-01
        return "test"
    return "val" if zlib.crc32(str(show).encode()) % 20 == 0 else "train"


def _corpus_split(pid) -> str:
    h = zlib.crc32(str(pid).encode()) % 10
    return "train" if h < 8 else ("val" if h == 8 else "test")


# ------------------------------------------------------------------ transitions

def _kexp_transitions() -> list[dict]:
    conn = sqlite3.connect(f"file:{config.DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT id, airdate_ts, show_id, recording_id, artist FROM plays "
        "WHERE is_music=1 AND airdate_ts >= strftime('%s','2020-01-01') "
        "AND airdate_ts < strftime('%s','2023-01-01') "
        "ORDER BY show_id, airdate_ts"
    ).fetchall()
    runs: list[list] = []
    current: list = []
    last_show = None
    last_ts = None
    run_no = 0
    for row in rows:
        if row["show_id"] != last_show or (last_ts and row["airdate_ts"] - last_ts > 900):
            if len(current) >= 2:
                runs.append(current)
            current = []
            run_no = 0
        if row["recording_id"]:
            current.append(row)
        else:
            if len(current) >= 2:
                runs.append(current)
            current = []
        last_show, last_ts = row["show_id"], row["airdate_ts"]
    if len(current) >= 2:
        runs.append(current)

    out = []
    for run in runs:
        run_no += 1
        seq = f"kexp:{run[0]['show_id']}:{run_no}"
        split = _kexp_split(run[0]["airdate_ts"], run[0]["show_id"])
        for i in range(1, len(run)):
            prev, nxt = run[i - 1], run[i]
            out.append({
                "source": "kexp", "sequence_id": seq, "position": i,
                "prev_id": prev["recording_id"], "next_id": nxt["recording_id"],
                "same_artist": _artist_key(prev["artist"]) == _artist_key(nxt["artist"]),
                "split": split,
            })
    return out


def _corpus_transitions() -> list[dict]:
    conn = sqlite3.connect(f"file:{config.DATA / 'corpus.sqlite'}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT pt.playlist_id, pt.position, pt.mbid, pt.artist, p.source "
        "FROM playlist_tracks pt JOIN playlists p ON p.id = pt.playlist_id "
        "ORDER BY pt.playlist_id, pt.position"
    ).fetchall()
    by_playlist = defaultdict(list)
    for row in rows:
        by_playlist[row["playlist_id"]].append(row)
    out = []
    for pid, items in by_playlist.items():
        source = items[0]["source"]
        run: list = []
        run_no = 0
        last_pos = None
        def flush():
            nonlocal run_no
            if len(run) < 2:
                return
            run_no += 1
            seq = f"{source}:{pid}:{run_no}"
            split = _corpus_split(pid)
            for i in range(1, len(run)):
                prev, nxt = run[i - 1], run[i]
                out.append({
                    "source": source, "sequence_id": seq, "position": i,
                    "prev_id": prev["mbid"], "next_id": nxt["mbid"],
                    "same_artist": _artist_key(prev["artist"]) == _artist_key(nxt["artist"]),
                    "split": split,
                })
        for item in items:
            if not item["mbid"]:
                flush()
                run = []
                last_pos = item["position"]
                continue
            if last_pos is not None and item["position"] != last_pos + 1:
                flush()
                run = []
            run.append(item)
            last_pos = item["position"]
        flush()
    return out


def build_transitions() -> pl.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = _kexp_transitions() + _corpus_transitions()
    frame = pl.DataFrame(rows)
    frame = frame.filter(pl.col("prev_id").is_not_null() & pl.col("next_id").is_not_null())
    assert frame["prev_id"].null_count() == 0 and frame["next_id"].null_count() == 0
    frame = frame.sort(["source", "sequence_id", "position"])
    # chain invariant: next of row p == prev of row p+1, positions contiguous
    check = frame.with_columns(
        pl.col("prev_id").shift(-1).over("sequence_id").alias("_next_prev"),
        pl.col("position").shift(-1).over("sequence_id").alias("_next_pos"),
    )
    bad = check.filter(
        (pl.col("_next_prev").is_not_null() & (pl.col("_next_prev") != pl.col("next_id")))
        | (pl.col("_next_pos").is_not_null() & (pl.col("_next_pos") != pl.col("position") + 1))
    )
    if bad.height:
        print(f"chain violations: {bad.height}; dropping affected sequences", flush=True)
        bad_df = bad.select("sequence_id").unique()
        frame = frame.join(bad_df, on="sequence_id", how="anti")
    frame.write_parquet(OUT / "transitions.parquet")
    print(frame.group_by("source").agg(pl.len().alias("transitions")).sort("source"), flush=True)
    print(frame.group_by("split").agg(pl.len().alias("transitions")).sort("split"), flush=True)
    return frame


# ---------------------------------------------------------------------- tracks

def _metadata() -> dict[str, dict]:
    out = {}
    kexp = sqlite3.connect(f"file:{config.DB}?mode=ro", uri=True)
    for rid, artist, title, album, release in kexp.execute(
        "SELECT recording_id, artist, song, album, release_date FROM plays"
        " WHERE recording_id IS NOT NULL AND recording_id != ''"
    ):
        out.setdefault(rid, {
            "artist": artist or "", "title": title or "", "album": album or "",
            "year": int((release or "")[:4]) if (release or "")[:4].isdigit() else None,
        })
    corpus = sqlite3.connect(f"file:{config.DATA / 'corpus.sqlite'}?mode=ro", uri=True)
    for mbid, artist, title, album in corpus.execute(
        "SELECT mbid, artist, title, album FROM playlist_tracks"
        " WHERE mbid IS NOT NULL AND mbid != ''"
    ):
        out.setdefault(mbid, {
            "artist": artist or "", "title": title or "", "album": album or "",
            "year": None,
        })
    return out


def _spica_energy() -> pl.Expr:
    """The same 0-1 axis Spica's analysis computes from its heads."""
    return (
        (pl.col("mood_aggressive") + pl.col("mood_party") + pl.col("danceability")
         + (1.0 - pl.col("mood_acoustic")) + (1.0 - pl.col("mood_relaxed"))) / 5.0
    ).clip(0.0, 1.0).alias("energy")


def _features() -> pl.DataFrame:
    low = pl.read_parquet(config.AB_DIR / "features.parquet")
    high = pl.read_parquet(config.AB_DIR / "highlevel.parquet").rename(
        {"hl_danceability": "danceability", "instrumental": "instrumental"})
    kexp = low.join(high, on="mbid", how="inner").rename({"energy": "energy_ab"})
    kexp = kexp.with_columns(_spica_energy()).select(
        ["mbid", "bpm", "key", "key_scale", "energy", *MOODS, "danceability",
         "timbre", "instrumental"])
    corpus = pl.read_parquet(config.AB_DIR / "corpus_features.parquet").drop(
        "danceability").rename(
        {"danceability_right": "danceability", "voice_instrumental": "instrumental",
         "energy": "energy_ab"})
    corpus = corpus.with_columns(_spica_energy()).select(
        ["mbid", "bpm", "key", "key_scale", "energy", *MOODS, "danceability",
         "timbre", "instrumental"])
    return pl.concat([kexp, corpus], how="vertical_relaxed").unique(
        subset=["mbid"], keep="first")


def build_tracks(transitions: pl.DataFrame) -> pl.DataFrame:
    ids = set(transitions["prev_id"].to_list()) | set(transitions["next_id"].to_list())
    ids.discard(None)
    meta = _metadata()
    features = _features()
    meta_rows = [{"id": tid, **meta.get(tid, {"artist": "", "title": "", "album": "", "year": None})}
                 for tid in ids]
    m = pl.DataFrame(meta_rows)
    t = m.join(features.rename({"mbid": "id"}), on="id", how="left")
    columns = ["id", "artist", "title", "album", "year", "bpm", "key", "key_scale",
               "energy", *MOODS, "danceability", "timbre", "instrumental"]
    t = t.select(columns).sort("id")
    t.write_parquet(OUT / "tracks.parquet")
    print("tracks", t.height, "with bpm", t["bpm"].is_not_null().sum(), flush=True)
    return t


# --------------------------------------------------------------------- context

FEAT = ["bpm", "camelot", "key_sin", "key_cos", "energy", *MOODS,
        "danceability", "timbre", "instrumental"]


def _vector(row) -> list[float] | None:
    if any(row[c] is None for c in FEAT if c not in ("camelot", "key_sin", "key_cos")):
        return None
    camelot = _camelot(row["key"], row["key_scale"])
    if camelot is None:
        return None
    return [row["bpm"] / 200.0, camelot / 12.0,
            math.sin(2 * math.pi * camelot / 12),
            math.cos(2 * math.pi * camelot / 12),
            row["energy"], *[row[m] for m in MOODS],
            row["danceability"], row["timbre"], row["instrumental"]]


def build_context(context: int = 6, negatives: int = 15) -> None:
    transitions = pl.read_parquet(OUT / "transitions.parquet")
    tracks = pl.read_parquet(OUT / "tracks.parquet")
    features = {}
    meta = {}
    for row in tracks.iter_rows(named=True):
        vector = _vector(row)
        if vector is not None:
            features[row["id"]] = vector
            meta[row["id"]] = _artist_key(row["artist"])
    by_seq = defaultdict(list)
    pools = defaultdict(set)
    for row in transitions.iter_rows(named=True):
        by_seq[(row["source"], row["sequence_id"], row["split"])].append(row)
        for tid in (row["prev_id"], row["next_id"]):
            if tid in features:
                pools[(row["source"], row["split"])].add(tid)

    import random
    rng = random.Random(42)
    groups = defaultdict(list)
    for (source, seq, split), rows in by_seq.items():
        rows = sorted(rows, key=lambda r: r["position"])
        for k in range(len(rows) - context + 1):
            window = rows[k:k + context]
            if any(r["position"] != rows[k]["position"] + j for j, r in enumerate(window)):
                continue
            ctx_ids = [r["prev_id"] for r in window]
            if any(tid not in features for tid in ctx_ids):
                continue
            pos_row = window[-1]
            pos_id = pos_row["next_id"]
            if pos_id not in features:
                continue
            artists = {meta.get(tid, "") for tid in ctx_ids} | {meta.get(pos_id, "")}
            pool = [tid for tid in pools[(source, split)]
                    if tid not in ctx_ids and tid != pos_id
                    and meta.get(tid, "") not in artists]
            if len(pool) < negatives:
                continue
            negs = rng.sample(pool, negatives)
            groups[split].append({
                "source": source, "sequence_id": seq, "split": split,
                "ctx": [features[tid] for tid in ctx_ids],
                "pos": features[pos_id],
                "negs": [features[tid] for tid in negs],
                "ctx_ids": ctx_ids, "pos_id": pos_id, "neg_ids": negs,
            })
    target = OUT / "context"
    target.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        frame = pl.DataFrame(groups[split])
        frame.write_parquet(target / f"{split}.parquet")
        print(f"context {split}: {frame.height:,}", flush=True)
        if frame.height:
            print(frame.group_by("source").agg(pl.len().alias("groups")).sort("source"), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("transitions", "tracks", "context", "all"))
    parser.add_argument("--context", type=int, default=6)
    parser.add_argument("--negatives", type=int, default=15)
    args = parser.parse_args()
    if args.command in ("transitions", "all"):
        tr = build_transitions()
    else:
        tr = pl.read_parquet(OUT / "transitions.parquet")
    if args.command in ("tracks", "all"):
        build_tracks(tr)
    if args.command in ("context", "all"):
        build_context(context=args.context, negatives=args.negatives)


if __name__ == "__main__":
    main()
