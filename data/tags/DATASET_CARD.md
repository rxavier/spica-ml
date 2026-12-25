---
license: other
task_categories:
  - tabular-regression
tags:
  - music
  - acousticbrainz
  - spotify
  - audio-features
size_categories:
  - 100K<n<1M
---

# Spica tags

702,325 recordings with a MusicBrainz recording id, the 377 AcousticBrainz
low-level features, and nine Spotify audio attributes. No audio is distributed or
needed.

Built by joining three sources on identifiers, with an exact artist/title
fallback for AB recordings the ISRC map cannot resolve:

1. **labels** — `GD-Studio/embeat_45m_spotify_tracks` (Spotify audio features),
   matched by ISRC or by exact normalised artist/title;
2. **recording ids** — the MusicBrainz ISRC → recording map, or the MusicBrainz
   recording title/artist index;
3. **features** — AcousticBrainz low-level descriptors, fetched by MBID.

4,043,263 MBIDs carry Spotify labels by ISRC globally. Of the 1,067,110
AcousticBrainz recordings with both feature blocks, 702,325 received Spotify
labels: 431,223 by ISRC and 271,102 by exact artist/title fallback.

## Files

- `tracks.parquet` — `mbid`, `artist`, `split`, `match_method` (when built with
  the artist/title fallback), the nine targets, and the 377 standardised feature
  columns.
- `meta.json` — feature order, standardisation mean/std and clip, target list,
  split seed, and per-method match counts overall and by split.

## Match methods

`match_method` records how the Spotify labels for each recording were attached:

- `isrc` — MusicBrainz ISRC map to embeat ISRC (preferred): **431,223** rows;
- `artist_title_unique` — exact normalised artist/title key that occurs once
  across the MusicBrainz recording index: **202,255** rows;
- `artist_title_year` — exact artist/title key shared by several recordings,
  accepted only when embeat `release_year` equals the MusicBrainz recording
  year: **68,847** rows.

On the prior 273,981-row ISRC table, leaving ISRC out and resolving by
artist/title recovered same-MBID matches at 97.3% precision for unique keys and
91.8% for year-gated ambiguous keys. Per-method counts overall and by split are
also in `meta.json`.

## Targets

`valence, energy, danceability, instrumentalness, acousticness, speechiness,
liveness, tempo, loudness` — Spotify's model outputs, not human annotations.

The shipped tagger (`rxavier/spica-tagger`) predicts six of these:
`valence, energy, danceability, instrumentalness, acousticness, loudness`.
`liveness`, `tempo`, and `speechiness` are intentionally omitted because they
are not relevant to Spica and transfer poorly from AcousticBrainz features
(test R² ≈ .33, .24, .65 in the 9-target model).

## Split

Artist-grouped 80/10/10, seed 0: 559,703 train / 72,222 val / 70,400 test.
Splitting by track leaks: artists recur across recordings.

## Caveats

- The labels are corporate model outputs; `tempo` and `liveness` do not transfer
  (a 510-dim student reaches R² ≈ .24 and .32 on them).
- Feature values in `tracks.parquet` are already standardised and clipped to ±10;
  lowlevel features use the transitions-ranker robust scaling (median /
  q84-q16) from the matching prep meta, so raw AcousticBrainz values map to the
  same normalised inputs as `rxavier/spica-ranker`.

## Licence

The AcousticBrainz features are CC0. The Spotify-derived targets are not ours to
licence; the table is published for research with no licence granted over the
underlying Spotify data.
