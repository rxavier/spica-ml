# spica-transitions

Data-only pipeline for the Spica transition dataset.

## Dataset

Processed datasets are published on Hugging Face:

https://huggingface.co/datasets/rxavier/spica-transitions

That repository is private. This GitHub repo contains **pipeline code**, not the
processed Parquet artifacts.

## Layout

- `data/` — dataset builds
  - `common/` — AB fetch and flatten, MB index and ISRC resolution, paths
  - `transitions/` — the radio archive corpus (`sources/`, `build/`)
  - `tags/` — the tag dataset (Spotify attributes, joined by ISRC)
- `train/` — models
  - `common/` — artist splits, metrics, the tabular students
  - `ranker/` — next-track ranker: preparation, training, evaluation, export
  - `tagger/` — vibe taggers: training, scoring, reports
- `data/data/` — local artifacts (`ab/`, `mb/`, `output/`); git-ignored

Modules are run from the repository root as `data.*` and `train.*` packages.

Intermediate datasets and their producers: [`DATASETS.md`](DATASETS.md).
Training results and the run leaderboard: [`train/ranker/RESULTS.md`](train/ranker/RESULTS.md).

Sources in the dataset (46 total) are **KEXP**, **BBC Radio**
1 / 2 / 6 Music, **WXYC**, **ABC** (Triple J and Double J), **NTS**, **WMBR**,
**WFMU** (full 2000–2026 archive), **KSDS**, **WREK**, **WPFW**, **WSLR**,
**WUVT**, **Echoes**, **Hearts of Space**, **BFFM**, **SRF 1 / SRF 3 / SRF Virus**,
12 NPR Cadence stations and 13 Spinitron community stations. **Deezer** editorial
playlists and **Jazz24** are excluded as non-DJ/editorial sources; The Current was
also dropped for its rotation (22% cost on KEXP and 42% on Deezer in evaluation).
What was tried and rejected, with the measured yield that decided it, is in
[`docs/scrape-attempts.md`](docs/scrape-attempts.md).

## Environments

Two independent projects, each with its own environment — the pipeline produces
parquet, the trainer consumes it, and neither imports the other:

```sh
uv sync --project data      # duckdb, polars, httpx, ...
uv sync --project train     # torch, numpy, pyarrow, ...
```

## Run the pipeline

From the sources (needs the KEXP database, the MB/AB dumps, and built per-source
`plays.parquet` files under `data/data/`):

```sh
# optional: release-aware disambiguation tables + source play overrides
uv run --project data python -m data.common.mb.disambiguate build
uv run --project data python -m data.common.mb.disambiguate apply

# after source builds (each ends with resolve/finalize + AB delta fetch)
uv run --project data python -m data.transitions.build.merge_radio
uv run --project data python -m data.transitions.build.fill_years
uv run --project data python -m data.transitions.build.build_features      # -> data/data/output/features/
uv run --project data python -m data.transitions.build.context_features    # -> data/data/output/context/
```

Dumps default to `~/spica-dumps`; override with `SPICA_DUMP_DIR`.
