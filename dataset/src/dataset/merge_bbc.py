"""Append the BBC programmes to the assembled dataset.

`build_dataset` reads the KEXP SQLite and the Deezer export, and those sources
were deleted once the dataset was assembled, so BBC joins at this stage instead:
the assembled tracks and transitions are read back, BBC rows are appended, and
the downstream stages (resolve_mbids -> fill_years -> build_features) run as
usual.

A programme is already a human sequence, but only adjacent music segments with a
small gap are genuinely consecutive: `gap_next` is the silence between the end of
one track and the start of the next, so a run breaks wherever it is missing or
outside [GAP_MIN, GAP_MAX]. Long gaps mean an unlisted track played in between.

Idempotent: any existing `bbc` rows are dropped before appending.
"""

from __future__ import annotations

import polars as pl

import config
from common import genres_for, k

OUT = config.DATASET
GAP_MIN, GAP_MAX = -2, 120


def runs(rows: list[dict]) -> list[list[dict]]:
    """Split a programme into runs of genuinely consecutive music segments."""
    out, cur = [], []
    for r in rows:
        if cur:
            gap = cur[-1]["gap_next"]
            if gap is None or not (GAP_MIN <= gap <= GAP_MAX):
                out.append(cur)
                cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


def run() -> None:
    plays = pl.read_parquet(config.BBC_DIR / "plays.parquet")
    tracks = pl.read_parquet(OUT / "tracks.parquet")
    trans = pl.read_parquet(OUT / "transitions.parquet")

    new_tracks: dict[str, dict] = {}
    new_trans: list[dict] = []
    seq_count = 0

    for g in plays.sort(["station", "airdate", "pid", "position"]).partition_by(
            ["station", "airdate", "pid"], maintain_order=True):
        rows = g.to_dicts()
        for run_no, chunk in enumerate(runs(rows)):
            if len(chunk) < 2:
                continue
            seq_count += 1
            station = chunk[0]["station"]
            seqid = f"{station}:{chunk[0]['airdate']}:{chunk[0]['pid']}:{run_no}"
            ids = []
            for r in chunk:
                key = f"{station}:{k(r['artist'])}:{k(r['title'])}"
                ids.append(key)
                if key not in new_tracks:
                    gs, how = genres_for(r["artist"], None, r["artist_mbid"])
                    new_tracks[key] = {
                        "id": key, "source": station, "artist": r["artist"],
                        "title": r["title"], "album": None, "year": None,
                        "mbid": None, "isrc": None, "genres": gs, "genre_source": how,
                    }
            for i in range(1, len(chunk)):
                a, b = chunk[i - 1], chunk[i]
                new_trans.append({
                    "source": station, "sequence_id": seqid, "position": i,
                    "prev_id": ids[i - 1], "next_id": ids[i],
                    "same_artist": k(a["artist"]) == k(b["artist"]),
                })

    print(f"bbc: {seq_count:,} sequences, {len(new_trans):,} transitions, "
          f"{len(new_tracks):,} distinct tracks", flush=True)

    tdf = pl.DataFrame(list(new_tracks.values()), infer_schema_length=None)
    rdf = pl.DataFrame(new_trans, infer_schema_length=None)

    keep = ~pl.col("source").str.starts_with("bbc")
    tracks = pl.concat([tracks.filter(keep), tdf], how="diagonal_relaxed")
    trans = pl.concat([trans.filter(keep), rdf], how="diagonal_relaxed")
    tracks.write_parquet(OUT / "tracks.parquet")
    trans.write_parquet(OUT / "transitions.parquet")

    print(f"assembled: tracks {tracks.height:,} | transitions {trans.height:,}")
    print(tracks.group_by("source").len().sort("source"))
    print(trans.group_by("source").len().sort("source"))


if __name__ == "__main__":
    run()
