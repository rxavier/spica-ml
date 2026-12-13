"""Prefer the MusicBrainz earliest-official year, keep a source year as fallback.

The old version dropped the column and replaced it with MB's, which threw away a
station-reported release year whenever MB had none. Now MB wins where it exists
and the source value survives otherwise, so "unknown" means both are missing.

Streamed: the catalogue is ~7M rows and this is a left join against the MB year
table, so the frame is sunk to a temp file and swapped in rather than
materialised (that eager join was the largest single allocation in the build).
"""

from __future__ import annotations

import polars as pl

from data.common import config

YEARS = config.MB_DIR / "recording_years.parquet"


def run():
    src = config.DATASET / "tracks.parquet"
    tmp = config.DATASET / "tracks.years.tmp.parquet"
    q = (
        pl.scan_parquet(src)
        .join(
            pl.scan_parquet(YEARS).select(["mbid", "year"]).rename({"year": "mb_year"}),
            on="mbid",
            how="left",
        )
        .with_columns(pl.coalesce(pl.col("mb_year").cast(pl.Int32), pl.col("year")).alias("year"))
        .drop("mb_year")
        # deterministic layout: the streaming join does not preserve input order
        .sort("id")
    )
    q.sink_parquet(tmp)
    tmp.replace(src)

    counts = (
        pl.scan_parquet(src)
        .select(pl.col("year").is_not_null().sum().alias("filled"), pl.len().alias("n"))
        .collect()
    )
    print("filled", counts["filled"][0], "/", counts["n"][0])

    # sync feature-track metadata if present; normally absent, since this runs
    # before build_features
    fp = config.FEATURES / "tracks.parquet"
    if fp.exists():
        ftmp = config.FEATURES / "tracks.years.tmp.parquet"
        years = pl.scan_parquet(src).select(["id", "year"])
        (
            pl.scan_parquet(fp)
            .drop("year")
            .join(years, on="id", how="left")
            .sort("id")
            .sink_parquet(ftmp)
        )
        ftmp.replace(fp)
        print("feature tracks", pl.scan_parquet(fp).select(pl.len()).collect().item())


if __name__ == "__main__":
    run()
