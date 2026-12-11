#!/usr/bin/env bash
# Rebuild the feature/context tables from the assembled source output.
#
# Starts at data/data/output/tracks.parquet (the merged, MBID-unresolved
# catalogue) and data/data/output/transitions.parquet. Everything before that
# is source ingestion + merge_radio, which needs the per-source caches.
#
# Stages, in this order -- fill_years must come between the cp and the build,
# or every track loses its MusicBrainz year:
#
#   resolve_mbids -> cp tracks_resolved.parquet tracks.parquet
#                 -> fill_years -> build_features -> context_features
#
# resolve_mbids is the memory-heavy stage (41M-row MusicBrainz index): run it
# on a machine with headroom, or under a cgroup cap. The rest are small.
#
#   ./rebuild_features.sh                 # all stages
#   SKIP_RESOLVE=1 ./rebuild_features.sh  # reuse tracks_resolved.parquet
#   PYTHON=/path/to/python ./rebuild_features.sh
#
# Without PYTHON it uses ./.venv/bin/python if present, else
# `uv run --project data python`.
set -euo pipefail

cd "$(dirname "$0")"
# Interpreter: an explicit PYTHON, else a local venv, else the data project's
# uv environment (the documented invocation).
if [ -n "${PYTHON:-}" ]; then
  py() { "$PYTHON" "$@"; }
elif [ -x .venv/bin/python ]; then
  py() { .venv/bin/python "$@"; }
else
  py() { uv run --project data python "$@"; }
fi

OUT=data/data/output

step() { printf '\n=== %s\n' "$*"; }

if [ "${SKIP_RESOLVE:-0}" != "1" ]; then
  step "resolve_mbids (heavy)"
  py -m data.transitions.build.resolve_mbids
  step "cp tracks_resolved.parquet -> tracks.parquet"
  cp "$OUT/tracks_resolved.parquet" "$OUT/tracks.parquet"
else
  step "skipping resolve_mbids; using the existing $OUT/tracks_resolved.parquet"
  cp "$OUT/tracks_resolved.parquet" "$OUT/tracks.parquet"
fi

step "fill_years (MusicBrainz year wins, source year is the fallback)"
py -m data.transitions.build.fill_years

step "build_features (lowlevel gate, 527 ll_ + 133 vector means)"
py -m data.transitions.build.build_features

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
