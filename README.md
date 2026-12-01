# spica-transitions

Data-only pipeline for the Spica transition dataset.

## Dataset

Processed datasets are published on Hugging Face:

https://huggingface.co/datasets/rxavier/spica

That repository is private. This GitHub repo contains **pipeline code**, not the
processed Parquet artifacts.

## Layout

- `dataset/src/` — source ingestion, MB/AB enrichment, dataset builders (modules
  directly, no package wrapper)
- `dataset/data/` — `ab/`, `mb/`, `output/`; git-ignored
- `dataset/src/pyproject.toml` — pipeline dependencies
- `train/` — next-track ranker: preparation, training, evaluation, export

Intermediate datasets and their producers: [`DATASETS.md`](DATASETS.md).
Training results and the run leaderboard: [`train/RESULTS.md`](train/RESULTS.md).

Sources in the dataset are **KEXP** and **Deezer editorial playlists**. The Current
was dropped: it is a tight rotation whose inclusion cost 22% on KEXP and 42% on
Deezer in evaluation.

## Environments

Two independent projects, each with its own environment — the pipeline produces
parquet, the trainer consumes it, and neither imports the other:

```sh
cd dataset/src && uv sync     # duckdb, polars, httpx, ...
cd train       && uv sync     # torch, numpy, pyarrow, ...
```

## Run the pipeline

From the sources (needs the KEXP database, Deezer tables and MB/AB dumps under
`dataset/data/`):

```sh
cd dataset/src
uv run python -m dataset.build_dataset
uv run python -m dataset.resolve_mbids
cp ../data/output/tracks_resolved.parquet ../data/output/tracks.parquet
uv run python -m dataset.fill_years
```

From the assembled dataset (no sources needed):

```sh
uv run python -m dataset.build_features      # -> dataset/data/output/features/
uv run python -m dataset.context_features    # -> dataset/data/output/context/
```

Dumps default to `/media/tmp/spica-transition-dumps`; override with `SPICA_DUMP_DIR`.
