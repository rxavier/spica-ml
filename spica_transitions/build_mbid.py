"""Build the both-endpoints-MBID subset from final_v3."""
from __future__ import annotations
from pathlib import Path
import polars as pl

ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/'data/final_v3'; OUT=ROOT/'data/mbid_transitions'

def run():
    t=pl.read_parquet(SRC/'transitions.parquet'); k=pl.read_parquet(SRC/'tracks.parquet')
    km=k.filter(pl.col('mbid').is_not_null() & (pl.col('mbid')!=''))
    j=t.join(km.select(['id','mbid']).rename({'mbid':'prev_mbid'}),left_on='prev_id',right_on='id',how='inner')
    j=j.join(km.select(['id','mbid']).rename({'mbid':'next_mbid'}),left_on='next_id',right_on='id',how='inner')
    j=j.select(['source','sequence_id','position','prev_id','next_id','same_artist','split','prev_mbid','next_mbid'])
    OUT.mkdir(parents=True,exist_ok=True)
    km.write_parquet(OUT/'tracks.parquet'); j.write_parquet(OUT/'transitions.parquet')
    print('tracks',km.height,'transitions',j.height)

if __name__=='__main__': run()
