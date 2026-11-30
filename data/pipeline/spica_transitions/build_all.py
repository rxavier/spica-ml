"""Rebuild source -> MBID -> features -> context -> manifest."""
from __future__ import annotations
import shutil
from pathlib import Path

from . import build_dataset, resolve_mbids, fill_years, build_features, context_features

ROOT=Path(__file__).resolve().parent.parent.parent.parent

def run():
    build_dataset.run()
    resolve_mbids.run()
    shutil.copyfile(ROOT/'data/final_v3/tracks_resolved.parquet', ROOT/'data/final_v3/tracks.parquet')
    fill_years.run()
    build_features.run()
    context_features.run(6,15,42,str(ROOT/'data/final_features_v3'),str(ROOT/'data/final_features_v3/context'),20000)
    print('build_all complete')

if __name__=='__main__': run()
