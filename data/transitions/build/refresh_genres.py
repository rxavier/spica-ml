"""Recompute genres once the recording MBID is known.

`merge_bbc` assigns genres at merge time, when all it has is the segment's
*artist* MusicBrainz id — so every BBC track sits at the artist tier, and KEXP
tracks that arrived without a recording id do too. After `resolve_mbids` the
recording id exists, and recording tags take precedence over artist tags.

Run after resolve_mbids, before fill_years.
"""

from __future__ import annotations

import polars as pl

from data.common import config
from data.common.helpers import genres_for

OUT = config.DATASET


def run() -> None:
    tk = pl.read_parquet(OUT / "tracks.parquet")
    cand = tk.filter(
        pl.col("mbid").is_not_null() & (pl.col("genre_source") != "recording_mbid")
    ).select("id", "artist", "mbid")
    print(f"candidates for a recording-level lookup: {cand.height:,} of {tk.height:,}", flush=True)

    rows = []
    improved = 0
    for r in cand.iter_rows(named=True):
        gs, how = genres_for(r["artist"], r["mbid"], None)
        if not gs:
            continue  # keep whatever the merge already found (e.g. station tags)
        rows.append({"id": r["id"], "genres2": gs, "gsrc2": how})
        if how == "recording_mbid":
            improved += 1

    upd = pl.DataFrame(rows, infer_schema_length=None)
    tk = (
        tk.join(upd, on="id", how="left")
        .with_columns(
            pl.coalesce(pl.col("genres2"), pl.col("genres")).alias("genres"),
            pl.coalesce(pl.col("gsrc2"), pl.col("genre_source")).alias("genre_source"),
        )
        .drop("genres2", "gsrc2")
    )
    tk.write_parquet(OUT / "tracks.parquet")

    print(f"upgraded to recording-level genres: {improved:,}")
    print(tk.group_by("genre_source").len().sort("len", descending=True))
    have = (
        tk.with_columns(pl.col("genres").list.len().gt(0).alias("g"))
        .group_by("source")
        .agg((100 * pl.col("g").mean()).round(1).alias("has_genre%"))
    )
    print(have.sort("source"))


if __name__ == "__main__":
    run()
