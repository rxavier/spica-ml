from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
AB_DIR = DATA / "ab"
DB = DATA / "kexp.sqlite"

KEXP_BASE = "https://api.kexp.org/v2/plays/"
KEXP_UA = "spica-transitions/0.1 (local research; contact: rafael@example.com)"

AB_BASE = (
    "https://data.metabrainz.org/pub/musicbrainz/acousticbrainz/dumps/"
    "acousticbrainz-lowlevel-features-20220623"
)
AB_FILES = {
    "rhythm": f"{AB_BASE}/acousticbrainz-lowlevel-features-20220623-rhythm.tar.zst",
    "tonal": f"{AB_BASE}/acousticbrainz-lowlevel-features-20220623-tonal.tar.zst",
    "lowlevel": f"{AB_BASE}/acousticbrainz-lowlevel-features-20220623-lowlevel.tar.zst",
}

# The validation window. KEXP only started populating recording_id around
# 2020-01, so 2020-2021 is the clean train slice and 2022 is the held-out test.
WINDOW_START = "2020-01-01"
WINDOW_END = "2022-12-31"

# Offset range that brackets 2020-01 .. 2022-12 (reverse chronological API).
# 540k ~= 2022-12, 990k ~= 2020-01. Extra rows are filtered client-side.
FETCH_START = 540_000
FETCH_END = 990_000
PAGE = 100
CONCURRENCY = 8

# A gap this long inside a show is treated as a break, not a transition.
SEGMENT_GAP_S = 900
