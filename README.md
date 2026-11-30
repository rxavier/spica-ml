# spica-transitions

Data pipeline for the Spica transition dataset.

## Layout

- `data/spica_transitions/` — ingestion, MB/AB enrichment, dataset builders
- `data/export/` — exact HF export layout (git-ignored)
- `data/README.md` — dataset card
- data artifacts and caches are git-ignored

Training code will live in `train/` later. This repo is data-only for now.

## Run

```sh
cd data
uv venv .venv
uv pip install -e .
PYTHONPATH=. .venv/bin/python -m spica_transitions.build_all
```

Heavy jobs need the MusicBrainz dumps and AB caches; see `data/README.md`.
