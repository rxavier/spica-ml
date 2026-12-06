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

273,981 recordings with a MusicBrainz recording id, the 377 AcousticBrainz
low-level features, and nine Spotify audio attributes. No audio is distributed or
needed.

Built by joining three sources on identifiers:

1. **labels** — `GD-Studio/embeat_45m_spotify_tracks` (Spotify audio features),
   by ISRC;
2. **recording ids** — the MusicBrainz ISRC → recording map;
3. **features** — AcousticBrainz low-level descriptors, fetched by MBID.

4,043,263 MBIDs carry Spotify labels; 273,981 of them also have AcousticBrainz
features (129,194 were confirmed absent and dropped).

## Files

- `tracks.parquet` — `mbid`, `artist`, `split`, the nine targets, and the 377
  standardised feature columns.
- `meta.json` — feature order, standardisation mean/std and clip, target list,
  split seed.

## Targets

`valence, energy, danceability, instrumentalness, acousticness, speechiness,
liveness, tempo, loudness` — Spotify's model outputs, not human annotations.

## Split

Artist-grouped 80/10/10, seed 0. Splitting by track leaks: artists recur across
recordings.

## Caveats

- The labels are corporate model outputs; `tempo` and `liveness` do not transfer
  (a 377-dim student reaches R² .23 and .36 on them).
- Feature values in `tracks.parquet` are already `(raw - mean) / std`, clipped to
  ±10; raw values come from AcousticBrainz by MBID.

## Licence

The AcousticBrainz features are CC0. The Spotify-derived targets are not ours to
licence; the table is published for research with no licence granted over the
underlying Spotify data.
