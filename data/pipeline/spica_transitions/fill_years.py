"""Fill missing track years from MusicBrainz release years."""
from __future__ import annotations
from pathlib import Path
import polars as pl

ROOT=Path(__file__).resolve().parent.parent.parent.parent
YEARS=ROOT/'data/mb/recording_years.parquet'

def run():
    k=pl.read_parquet(ROOT/'data/final_v3/tracks.parquet')
    y=pl.read_parquet(YEARS).select(['mbid','year']).rename({'year':'mb_year'})
    k=k.drop('year').join(y,on='mbid',how='left').with_columns(
        pl.col('mb_year').cast(pl.Int32).alias('year')
    ).drop('mb_year')
    k.write_parquet(ROOT/'data/final_v3/tracks.parquet')
    print('filled',k.filter(pl.col('year').is_not_null()).height,'/',k.height)
    # sync feature-track metadata if present
    fp=ROOT/'data/final_features_v3/tracks.parquet'
    if fp.exists():
        f=pl.read_parquet(fp).drop('year')
        f=f.join(k.select(['id','year']),on='id',how='left')
        f.write_parquet(fp)
        print('feature tracks',f.height)

if __name__=='__main__': run()
