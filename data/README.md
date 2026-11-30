---
configs:
  - config_name: default
    data_files:
      - split: train
        path: train.parquet
      - split: validation
        path: val.parquet
      - split: test
        path: test.parquet
---

# spica

Source-keyed radio transition dataset for next-track ranking.

## Files

- `train.parquet`, `val.parquet`, `test.parquet` — training groups
- `tracks.parquet` — feature-track metadata and 71 AB dims
- `raw/transitions.parquet` — all source-keyed transitions
- `raw/tracks.parquet` — all source-keyed tracks
- `source/kexp/plays.parquet`
- `source/deezer/{playlists,tracks}.parquet`
- `source/thecurrent/{tracks,transitions}.parquet`
- `source/ab/{highlevel_full,lowlevel_full}.parquet`
- `source/mb/{recordings,recording_years,*_genres_full,release_group_tracks}.parquet`
- `code/` — builders

## Counts

- **4,269,663 raw transitions**
- **1,863,021 raw track rows**
- **235,005 unique MBIDs**
- Genre: **1,331,038 / 1,863,021 tracks (71.4%)**
- Raw split: train **3,889,000** · val **177,095** · test **203,568**

Training rows: **1,506,756** total.

| split | rows | N=6 |
|---|---:|---:|
| train | 1,055,762 | 256,228 |
| val | 300,760 | 73,008 |
| test | 150,234 | 35,965 |

Feature tracks: **452,898**; **427,045** with MB year; **379,279** with genre.

Compared with the pre-year context set (1,576,217), requiring years on all 16 tracks removed 69,461 rows (**4.4%**).

## Training rows

Required on all context, positive, and 15 negative tracks:

- non-empty artist
- non-empty title
- non-null MB year
- all 71 AB high-level dims

Optional:

- genres (empty list allowed)

No album field is included.

Columns:

```text
source, sequence_id, split
ctx, pos, negs
ctx_ids, pos_id, neg_ids, ctx_len
ctx_artist, ctx_title, ctx_year, ctx_genres
pos_artist, pos_title, pos_year, pos_genres
neg_artist, neg_title, neg_year, neg_genres, neg_type
```

Shapes:

- `ctx`: list of up to 6 × 71 floats
- `pos`: 71 floats
- `negs`: 15 × 71 floats
- metadata lists match `ctx`/`negs` lengths
- `neg_type`: `random`, `same_artist`, `same_genre`, or `genre_leap`

Negative mix (train): random **5,571,848** · same_artist **3,974,788** · same_genre **3,146,802** · genre_leap **3,142,992**.

## Decisions

- Main raw data is source-keyed; no MBID requirement.
- Sources: KEXP, Deezer editorial, 89.3 The Current.
- ListenBrainz, NTS, WFMU excluded.
- MBID resolution: existing MBID → release-group + title → exact normalized artist/title.
- Year: earliest official MusicBrainz release year only. No source-year fallback.
- A missing year or non-empty artist/title breaks the sequence.
- Genre precedence: recording MBID → artist MBID → vote-ranked canonical artist name → alias name → unknown.
- Genre tags: top 6 per recording/artist/alias.
- No show/editorial genre fallback.
- Context: max 6, min 1; 15 mixed negatives; no prefix augmentation materialized.
- Negatives: 5 random, 4 same-artist sharp, 3 same-genre hard, 3 coarse-class genre-leap; fallback random.
- Genre-leap requires a different Rosamerica coarse class from context + positive.
- Training splits: sequence-level hash, 70/20/10.
- No audio analysis in the feature path.
- Full low-level vectors stored; no high-level synthesis applied.

## Rebuild

```bash
.venv/bin/python -m spica_transitions.mb_recordings
.venv/bin/python -m spica_transitions.mb_years
.venv/bin/python -m spica_transitions.mb_genres
.venv/bin/python -m spica_transitions.build_all
```

`build_all`: `build_dataset` → `resolve_mbids` → `fill_years` → `build_features` → `context_features`.
