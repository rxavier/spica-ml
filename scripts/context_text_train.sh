#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python -u -m spica_transitions.context_text train \
  --model cross-encoder/ms-marco-TinyBERT-L-2-v2 --epochs 2 --batch 128 \
  > logs/ctx_tiny.log 2>&1
.venv/bin/python -u -m spica_transitions.context_text train \
  --model cross-encoder/ms-marco-MiniLM-L-6-v2 --epochs 2 --batch 128 \
  > logs/ctx_mini.log 2>&1
echo CONTEXT_TEXT_DONE
