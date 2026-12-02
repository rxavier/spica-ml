"""Append the radio sources (BBC, WXYC) to the assembled dataset.

`build_dataset` reads the KEXP SQLite and the Deezer export, and those sources
were deleted once the dataset was assembled, so radio joins at this stage
instead: the assembled tracks and transitions are read back, the radio rows are
appended, and the downstream stages (resolve_mbids -> refresh_genres ->
fill_years -> build_features) run as usual.

A programme is already a human sequence, but only adjacent plays with a small gap
are genuinely consecutive, so a run breaks wherever the gap is missing or outside
the station's window:

    bbc*   [-2, 120] s   silence between the end of one track and the next start
    wxyc   [0, 480] s    interval between starts (the API has no durations)

Idempotent: any existing radio rows are dropped before appending.
"""

from __future__ import annotations

import re

import polars as pl

import config
from common import genres_for, k

OUT = config.DATASET
GAP = {"bbc6": (-2, 120), "bbc1": (-2, 120), "bbc2": (-2, 120), "wxyc": (0, 480)}
PLAYS = [config.BBC_DIR / "plays.parquet", config.WXYC_DIR / "plays.parquet"]


def station_genres(tags: list[str]) -> list[str]:
    """Station tags, normalised onto the MusicBrainz vocabulary."""
    out, seen = [], set()
    for t in tags:
        g = re.sub(r"\s+", " ", str(t).lower().replace("&", "and")).strip()
        if g and g not in seen:
            seen.add(g)
            out.append(g)
    return out


def runs(rows: list[dict], station: str) -> list[list[dict]]:
    lo, hi = GAP.get(station, (-2, 120))
    out, cur = [], []
    for r in rows:
        if cur:
            gap = cur[-1]["gap_next"]
            if gap is None or not (lo <= gap <= hi):
                out.append(cur)
                cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


def run() -> None:
    available = [p for p in PLAYS if p.exists()]
    plays = pl.concat([pl.read_parquet(p) for p in available], how="diagonal_relaxed")
    tracks = pl.read_parquet(OUT / "tracks.parquet")
    trans = pl.read_parquet(OUT / "transitions.parquet")

    new_tracks: dict[str, dict] = {}
    new_trans: list[dict] = []
    seq_count = 0

    for g in plays.sort(["station", "airdate", "pid", "position"]).partition_by(
            ["station", "airdate", "pid"], maintain_order=True):
        rows = g.to_dicts()
        station = rows[0]["station"]
        for run_no, chunk in enumerate(runs(rows, station)):
            if len(chunk) < 2:
                continue
            seq_count += 1
            seqid = f"{station}:{chunk[0]['airdate']}:{chunk[0]['pid']}:{run_no}"
            ids = []
            for r in chunk:
                key = f"{station}:{k(r['artist'])}:{k(r['title'])}"
                ids.append(key)
                if key not in new_tracks:
                    gs, how = genres_for(r["artist"], None, r.get("artist_mbid"))
                    if not gs and r.get("station_tags"):
                        gs = station_genres(r["station_tags"])
                        how = "station_tags"
                    new_tracks[key] = {
                        "id": key, "source": station, "artist": r["artist"],
                        "title": r["title"], "album": None,
                        "year": r.get("release_year"),
                        "mbid": None, "isrc": None, "genres": gs, "genre_source": how,
                    }
            for i in range(1, len(chunk)):
                a, b = chunk[i - 1], chunk[i]
                new_trans.append({
                    "source": station, "sequence_id": seqid, "position": i,
                    "prev_id": ids[i - 1], "next_id": ids[i],
                    "same_artist": k(a["artist"]) == k(b["artist"]),
                })

    print(f"radio: {seq_count:,} sequences, {len(new_trans):,} transitions, "
          f"{len(new_tracks):,} distinct tracks", flush=True)

    tdf = pl.DataFrame(list(new_tracks.values()), infer_schema_length=None)
    rdf = pl.DataFrame(new_trans, infer_schema_length=None)

    keep = ~pl.col("source").is_in(list(GAP))
    tracks = pl.concat([tracks.filter(keep), tdf], how="diagonal_relaxed")
    trans = pl.concat([trans.filter(keep), rdf], how="diagonal_relaxed")
    tracks.write_parquet(OUT / "tracks.parquet")
    trans.write_parquet(OUT / "transitions.parquet")

    print(f"assembled: tracks {tracks.height:,} | transitions {trans.height:,}")
    print(tracks.group_by("source").len().sort("source"))
    print(trans.group_by("source").len().sort("source"))


if __name__ == "__main__":
    run()
