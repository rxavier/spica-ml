"""Rebuild source -> MBID -> features -> context -> manifest."""
from __future__ import annotations
from .. import config
import shutil
from pathlib import Path

from . import build_dataset, resolve_mbids, fill_years, build_features, context_features

from ..paths import ROOT

def run():
    build_dataset.run()
    resolve_mbids.run()
    shutil.copyfile(config.FINAL_DATASET/'tracks_resolved.parquet', config.FINAL_DATASET/'tracks.parquet')
    fill_years.run()
    build_features.run()
    context_features.run(6,15,42,str(config.FEATURE_DATASET),str(config.FEATURE_DATASET/'context'),20000)
    print('build_all complete')

if __name__=='__main__': run()
