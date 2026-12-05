"""Recover source years that the old fill_years discarded.

`fill_years` used to drop the year column and replace it with MusicBrainz's, so
every track whose recording has no official MB release date lost the year its
source reported (KEXP's `release_date`). `tracks_unresolved.parquet` is a snapshot
from before that, and still carries those values.

This fills nulls only: MusicBrainz stays authoritative, and a year is added back
only where the current table has nothing.
"""

from __future__ import annotations

import polars as pl

from data.common import config

OUT = config.DATASET
SNAPSHOT = OUT / "tracks_unresolved.parquet"


def run() -> None:
    if not SNAPSHOT.exists():
        print("no snapshot; nothing to recover")
        return
    k = pl.read_parquet(OUT / "tracks.parquet")
    old = (pl.read_parquet(SNAPSHOT, columns=["id", "year"])
             .rename({"year": "source_year"}))
    before = k["year"].is_not_null().mean()

    k = (k.join(old, on="id", how="left")
          .with_columns(pl.coalesce(pl.col("year"), pl.col("source_year")).alias("year"))
          .drop("source_year"))
    k.write_parquet(OUT / "tracks.parquet")

    after = k["year"].is_not_null().mean()
    print(f"year coverage {100*before:.1f}% -> {100*after:.1f}%")


if __name__ == "__main__":
    run()
