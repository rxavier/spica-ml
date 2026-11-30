# spica-transitions

Data-only pipeline for the Spica transition dataset.

## Dataset

Processed datasets are published on Hugging Face:

https://huggingface.co/datasets/rxavier/spica

That repository is private. This GitHub repo contains **pipeline code**, not the
processed Parquet artifacts.

## Layout

- `data/spica_transitions/` — source ingestion, MB/AB enrichment, dataset builders
- `data/pyproject.toml` — data pipeline dependencies
- local data, caches, and exports are git-ignored

Intermediate datasets and their producers: [`DATASETS.md`](DATASETS.md).

Training code will live in `train/` later.

## Run

```sh
cd data
uv venv .venv
uv pip install -e .
.venv/bin/python -m spica_transitions.build_all
```

MB/AB dumps are read from `SPICA_DUMP_DIR` (default:
`/media/tmp/spica-transition-dumps`).
