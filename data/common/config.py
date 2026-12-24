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
SPINITRON_DIR = DATA / "spinitron"
KSDS_DIR = DATA / "ksds"
SR_DIR = DATA / "sr"
BFFM_DIR = DATA / "bffm"
SRG_DIR = DATA / "srg"
WFMU_DIR = DATA / "wfmu"
WREK_DIR = DATA / "wrek"
CONFESSOR_DIR = DATA / "confessor"
WUVT_DIR = DATA / "wuvt"
ECHOES_DIR = DATA / "echoes"
HOS_DIR = DATA / "hos"
# The 527 numeric lowlevel descriptors, keyed by MBID; joined into the catalogue
# by build_features. This is the only AB level the model consumes, and the only
# one the build ships.
LOWLEVEL = AB_DIR / "lowlevel_numeric.parquet"
LOWLEVEL_DIM = 527
# The vector means (mfcc, gfcc, band means) the ranker reads beside the scalars,
# keyed by MBID. Joined into the catalogue like the lowlevel block, so the
# published tracks.parquet carries the whole model input.
VECTORS = AB_DIR / "lowlevel_vectors.parquet"
# The output tree, one directory per join:
#   output/             assembled from the sources: source-keyed tracks, years, MBIDs
#   output/features/    after joining AcousticBrainz; only tracks with a lowlevel vector
#   output/context/     context/positive rows built from the feature transitions
# DuckDB spill space. The stages that set `temp_directory` create the
# subdirectory they use, so a tree without data/data/tmp still runs.
TMP = DATA / "tmp"
DATASET = DATA / "output"
FEATURES = DATASET / "features"
CONTEXT = DATASET / "context"
DUMP_DIR = Path(os.environ.get("SPICA_DUMP_DIR", Path.home() / "spica-dumps")).expanduser()
