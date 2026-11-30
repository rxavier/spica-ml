# Intermediate datasets

Processed data lives on Hugging Face:
https://huggingface.co/datasets/rxavier/spica

This document describes how the intermediate files are produced.

## Pipeline

```text
KEXP API / Deezer API / The Current CSVs
        -> source/
MB core + derived dumps
        -> source/mb/
AcousticBrainz API/data
        -> source/ab/
        -> raw/       source-keyed transitions/tracks
        -> tracks.parquet + train/val/test.parquet
```

## Source tables

### `source/kexp/plays.parquet`

- Producer: `spica_transitions.sources.kexp.fetch()`
- Input: KEXP v2 API
- Output: one row per play
- Key fields: `id`, `airdate`, `show_id`, `song`, `artist`, `recording_id`, `release_date`, `artist_ids`
- SQLite intermediate: `data/kexp.sqlite` (`raw_pages`, `plays`)
- SQLite is only an ingestion cache; it is not published or used for training.

### `source/deezer/{playlists,tracks}.parquet`

- Producer: `spica_transitions.sources.deezer.run()`
- Input: Deezer editorial playlists
- Output: playlist metadata + ordered track rows with ISRC
- SQLite intermediate: `data/deezer.sqlite`
- User-created public playlists are excluded.
- ISRC→MBID resolution is external to this source export.

### `source/thecurrent/{tracks,transitions}.parquet`

- Producer: `spica_transitions.sources.thecurrent.run()`
- Input: The Current annual CSV playlists
- Output: unique tracks + gap-split station sequences
- MBID resolution: release-group + title, then release/title.
- `year` comes from the source CSV at this stage; training uses MB years.

### `source/mb/recordings.parquet`

- Producer: `spica_transitions.mb.mb_recordings`
- Input: MusicBrainz core dump
- Output: 41.1M recording rows (`mbid`, `title`, `artist`, normalized keys)
- Used for artist/title MBID resolution.

### `source/mb/recording_years.parquet`

- Producer: `spica_transitions.mb.mb_years`
- Input: MB `release`, `release_country`, `medium`, `track`, `recording`, `release_status`
- Output: recording MBID → earliest official release year.
- No source-year fallback is used for training.

### `source/mb/recording_genres_full.parquet`

- Producer: `spica_transitions.mb.mb_genres`
- Input: MB `genre`, `tag`, `recording_tag`, `recording`
- Output: recording MBID → top 6 genre tags + vote sum.

### `source/mb/artist_genres_full.parquet`

- Producer: `spica_transitions.mb.mb_genres`
- Input: MB `artist_tag`, `artist`
- Output: artist MBID → top 6 genres + vote sum.

### `source/mb/artist_genres_alias_full.parquet`

- Producer: `spica_transitions.mb.mb_genres`
- Input: artist tags + `artist_alias`
- Output: alias name → top 6 genres.

### `source/mb/release_group_tracks.parquet`

- Producer: `spica_transitions.mb.mb_release_groups`
- Input: MB release-group/release/medium/track/recording tables
- Output: release-group GID → release → recording MBID + title.
- Used to resolve The Current `album_mbid`.

### `source/ab/highlevel_full.parquet`

- Producer: `spica_transitions.ab.ab_highlevel`
- Input: AcousticBrainz high-level API, batched by 25 MBIDs
- Output: 222,344 MBIDs × 71 dimensions.
- Cache: `data/ab/highlevel_cache.sqlite`.
- Missing MBIDs are absent; no imputation.

### `source/ab/lowlevel_full.parquet`

- Producer: `spica_transitions.ab.ab_lowlevel` + `flatten_lowlevel`
- Input: AcousticBrainz low-level API
- Output: 213,002 MBIDs × full low-level vectors.
- Cache: `data/ab/lowlevel_cache.sqlite`.

## Raw dataset

### `raw/transitions.parquet`

- Producer: `spica_transitions.dataset.build_dataset`
- Input: KEXP plays, Deezer tracks, The Current sequences
- Output: source-keyed transitions
- Fields: `source`, `sequence_id`, `position`, `prev_id`, `next_id`, `same_artist`, `split`
- Exactly **4,269,663** rows.

### `raw/tracks.parquet`

- Producer: `spica_transitions.dataset.build_dataset`
- Output: **1,863,021** source-keyed tracks
- Fields include artist/title/album/year/MBID/ISRC/genres/genre_source.
- `id` is source-specific; no global track ID.

## Feature/training dataset

### `tracks.parquet`

- Producer: `spica_transitions.dataset.build_features`
- Input: raw tracks/transitions + AB high-level
- Output: **452,898** tracks with 71 AB dims
- No album column.
- Year is MB earliest official only.

### `train.parquet`, `val.parquet`, `test.parquet`

- Producer: `spica_transitions.dataset.context_features`
- Input: feature tracks/transitions
- Output: context groups with 1 positive and up to 6 prior plays; negatives are **not** materialised
- Context: max 6, min 1.
- Context and positive tracks require non-empty artist/title, MB year, and 71 AB dims.
- Genre is optional.
- Splits: sequence-level hash, 70/20/10.
- `build_features` assigns this split and **overwrites** the year-based split that
  `build_dataset` writes into `raw/transitions.parquet` (KEXP by release year, The
  Current by airplay year, Deezer by playlist hash). The raw splits are superseded
  and must not be read as the training split. Sequences are additionally broken
  where a track lacks AB features, so feature-split sequence ids carry a run
  suffix (`<sequence>:<run>`).
- Negatives: none. Mining is the trainer's responsibility. The previous revision
  shipped 15 per row, sampled uniformly over distinct tracks (while positives are
  frequency-weighted) with the hard types taken as the *farthest* tracks in
  standardised AB space — both of which let a model win without using the context.
  Recommended: in-batch sampling, or frequency-matched draws from `tracks.parquet`.

Counts:

| split | rows |
|---|---:|
| train | 1,055,762 |
| val | 300,760 |
| test | 150,234 |

## Rebuild

```sh
cd data
uv venv .venv
uv pip install -e .
.venv/bin/python -m spica_transitions.build_all
```

`build_all` runs:

`build_dataset` → `resolve_mbids` → `fill_years` → `build_features` → `context_features`

Separate upstream steps:

- `spica_transitions.mb.mb_recordings`
- `spica_transitions.mb.mb_years`
- `spica_transitions.mb.mb_genres`
- `spica_transitions.mb.mb_release_groups`
- `spica_transitions.ab.ab_highlevel fetch/build`
- `spica_transitions.ab.ab_lowlevel fetch`
- `spica_transitions.ab.flatten_lowlevel`

Dumps default to `/media/tmp/spica-transition-dumps`; override with `SPICA_DUMP_DIR`.
