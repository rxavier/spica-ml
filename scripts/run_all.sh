#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

$PY -m spica_transitions fetch-kexp
$PY -m spica_transitions fetch-ab
$PY -m spica_transitions build-ab
$PY -m spica_transitions build-pairs --negatives 4
$PY -m spica_transitions stats
