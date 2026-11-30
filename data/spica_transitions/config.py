import os
from pathlib import Path

from .paths import ROOT

DATA = ROOT / "data"
RAW = DATA / "raw"
KEXP_DB = DATA / "kexp.sqlite"
CORPUS_DB = DATA / "corpus.sqlite"
DEEZER_DIR = DATA / "deezer"
THECURRENT_DIR = DATA / "thecurrent"
AB_DIR = DATA / "ab"
MB_DIR = DATA / "mb"
FINAL_DATASET = DATA / "final_v3"
FEATURE_DATASET = DATA / "final_features_v3"
EXPORT_DIR = DATA / "export"
DUMP_DIR = Path(os.environ.get("SPICA_DUMP_DIR", "/media/tmp/spica-transition-dumps"))
