import os
from pathlib import Path

from .paths import ROOT

DATA = ROOT / "data"
RAW = DATA / "raw"
KEXP_DB = DATA / "kexp.sqlite"
DEEZER_DB = DATA / "deezer.sqlite"
DEEZER_DIR = DATA / "deezer"
AB_DIR = DATA / "ab"
MB_DIR = DATA / "mb"
BBC_DIR = DATA / "bbc"
WXYC_DIR = DATA / "wxyc"
ABC_DIR = DATA / "abc"
WMBR_DIR = DATA / "wmbr"
CADENCE_DIR = DATA / "cadence"
# The 527 numeric lowlevel descriptors, keyed by MBID; joined into the catalogue
# by build_features, so the published tracks.parquet carries both AB levels.
LOWLEVEL = AB_DIR / "lowlevel_numeric.parquet"
LOWLEVEL_DIM = 527
# The output tree, one directory per join:
#   output/             assembled from the sources: source-keyed tracks, years, MBIDs
#   output/features/    after joining AcousticBrainz; only tracks with all 71 dims
#   output/context/     context/positive rows built from the feature transitions
DATASET = DATA / "output"
FEATURES = DATASET / "features"
CONTEXT = DATASET / "context"
DUMP_DIR = Path(os.environ.get("SPICA_DUMP_DIR", "/media/spica-cache/spica-transition-dumps"))
