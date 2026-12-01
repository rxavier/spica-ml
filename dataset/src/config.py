import os
from pathlib import Path

from paths import ROOT

DATA = ROOT / "data"
RAW = DATA / "raw"
KEXP_DB = DATA / "kexp.sqlite"
DEEZER_DB = DATA / "deezer.sqlite"
DEEZER_DIR = DATA / "deezer"
AB_DIR = DATA / "ab"
MB_DIR = DATA / "mb"
# The output tree, one directory per join:
#   output/             assembled from the sources: source-keyed tracks, years, MBIDs
#   output/features/    after joining AcousticBrainz; only tracks with all 71 dims
#   output/context/     context/positive rows built from the feature transitions
DATASET = DATA / "output"
FEATURES = DATASET / "features"
CONTEXT = DATASET / "context"
DUMP_DIR = Path(os.environ.get("SPICA_DUMP_DIR", "/media/tmp/spica-transition-dumps"))
