#!/usr/bin/env bash
# Rebuild the assembled + feature/context tables from the source parquets.
#
# Each source's plays.parquet already carries its resolved `mbid`: resolution
# and the AcousticBrainz delta fetch happen in the source builds
# (data/transitions/sources/resolve.py), so there is no resolution stage here.
#
# Starts from the per-source plays.parquet files plus the kept assembled tables
# (KEXP, Deezer: output/tracks.parquet and output/transitions.parquet).
#
# Stages, in this order -- fill_years must come after merge_radio and before
# build_features, or tracks lose their MusicBrainz year:
#
#   merge_radio -> fill_years -> build_features -> context_features
#
# Run on a machine with headroom (the desktop): build_features peaks ~11 GB.
#
#   PYTHON=/path/to/python ./rebuild_features.sh
#
# Without PYTHON it uses ./.venv/bin/python if present, else
# `uv run --project data python`.
set -euo pipefail

cd "$(dirname "$0")"
if [ -n "${PYTHON:-}" ]; then
  py() { "$PYTHON" "$@"; }
elif [ -x .venv/bin/python ]; then
  py() { .venv/bin/python "$@"; }
else
  py() { uv run --project data python "$@"; }
fi

step() { printf '\n=== %s\n' "$*"; }

step "merge_radio (rebuilt radio sources + kept kexp/deezer)"
py -m data.transitions.build.merge_radio

step "fill_years (MusicBrainz year wins, source year is the fallback)"
py -m data.transitions.build.fill_years

step "build_features (lowlevel gate, 527 ll_ + 133 vector means)"
py -m data.transitions.build.build_features \
  --memory-limit "${DUCKDB_MEMORY:-10GB}" --threads "${DUCKDB_THREADS:-4}"

step "context_features (ids and metadata only)"
py -m data.transitions.build.context_features

step "done"
py - <<'EOF'
import duckdb

c = duckdb.connect()
c.execute("SET memory_limit='1GB'")
d = "data/data/output"
n, years = c.execute(
    f"select count(*), count(year) from read_parquet('{d}/features/tracks.parquet')"
).fetchone()
cols = len(c.execute(f"describe select * from read_parquet('{d}/features/tracks.parquet')").fetchall())
print(f"catalogue {n:,} rows, {cols} columns, {years:,} with a year")
for s in ("train", "val", "test"):
    rows = c.execute(f"select count(*) from read_parquet('{d}/context/{s}.parquet')").fetchone()[0]
    print(s, f"{rows:,}")
EOF
