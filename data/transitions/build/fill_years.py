"""Prefer the MusicBrainz earliest-official year, keep a source year as fallback.

The old version dropped the column and replaced it with MB's, which threw away a
station-reported release year whenever MB had none. Now MB wins where it exists
and the source value survives otherwise, so "unknown" means both are missing.
"""

from __future__ import annotations

import polars as pl

from data.common import config

YEARS = config.MB_DIR / "recording_years.parquet"


def run():
    k = pl.read_parquet(config.DATASET / "tracks.parquet")
    y = pl.read_parquet(YEARS).select(["mbid", "year"]).rename({"year": "mb_year"})
    k = (
        k.join(y, on="mbid", how="left")
        .with_columns(
            pl.coalesce(pl.col("mb_year").cast(pl.Int32), pl.col("year"))
            .alias("year"))
        .drop("mb_year")
    )
    k.write_parquet(config.DATASET / "tracks.parquet")
    print("filled", k.filter(pl.col("year").is_not_null()).height, "/", k.height)
    # sync feature-track metadata if present
    fp = config.FEATURES / "tracks.parquet"
    if fp.exists():
        f = pl.read_parquet(fp).drop("year")
        f = f.join(k.select(["id", "year"]), on="id", how="left")
        f.write_parquet(fp)
        print("feature tracks", f.height)


if __name__ == "__main__":
    run()
