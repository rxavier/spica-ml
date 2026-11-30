"""Write a compact build manifest for the v3 dataset."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from pathlib import Path
import polars as pl

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'data/hf_v3/manifest.json'

def count(p):
    return pl.scan_parquet(p).select(pl.len()).collect().item()

def run():
    files={
      'transitions':'data/final_v3/transitions.parquet',
      'tracks':'data/final_v3/tracks.parquet',
      'mbid_transitions':'data/mbid_transitions/transitions.parquet',
      'mbid_tracks':'data/mbid_transitions/tracks.parquet',
      'features_transitions':'data/final_features_v3/transitions.parquet',
      'features_tracks':'data/final_features_v3/tracks.parquet',
      'context_train':'data/final_features_v3/context/train.parquet',
      'context_val':'data/final_features_v3/context/val.parquet',
      'context_test':'data/final_features_v3/context/test.parquet',
      'highlevel':'data/ab/highlevel_full.parquet',
      'lowlevel':'data/ab/lowlevel_full.parquet',
      'recordings':'data/mb/recordings.parquet',
      'recording_genres':'data/mb/recording_genres_full.parquet',
      'artist_genres':'data/mb/artist_genres_full.parquet',
      'artist_genres_alias':'data/mb/artist_genres_alias_full.parquet',
    }
    counts={k:count(ROOT/p) for k,p in files.items()}
    sizes={k:(ROOT/p).stat().st_size for k,p in files.items()}
    k=pl.read_parquet(ROOT/'data/final_v3/tracks.parquet')
    mbid=k.filter(pl.col('mbid').is_not_null() & (pl.col('mbid')!=''))
    manifest={
      'built_at':datetime.now(timezone.utc).isoformat(),
      'counts':counts,
      'sizes':sizes,
      'main':{'tracks':k.height,'mbid_tracks':mbid.height,'unique_mbids':mbid['mbid'].n_unique(),
              'genre_tracks':int((k['genres'].list.len()>0).sum())},
      'splits':{'root':{'train':3889000,'val':177095,'test':203568}},
      'feature_splits':{'train':counts['context_train'],'val':counts['context_val'],'test':counts['context_test']},
      'ab':{'highlevel_mbids':counts['highlevel'],'lowlevel_mbids':counts['lowlevel']},
      'genre_maps':{'recordings':counts['recording_genres'],'artists':counts['artist_genres'],'aliases':counts['artist_genres_alias']},
    }
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(manifest,indent=2))
    print('wrote',OUT)

if __name__=='__main__': run()
