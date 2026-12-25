# Tag dataset

Training table for the Spotify-attribute student: recording MBID, the 377
AcousticBrainz low-level features, and nine continuous Spotify attributes. Built
without audio: the labels join by ISRC, with an exact artist/title fallback for
AB recordings the ISRC map cannot resolve; the features come from the
AcousticBrainz API by MBID.

## Build

Two match sources feed `build_spotify.py`:

1. **ISRC (preferred):** `isrc_map.parquet` intersected with embeat ISRCs. The
   build does this join directly unless `--matched mbid,isrc.parquet` is given.
2. **Exact artist/title fallback:** `resolve_artist_title.py` targets AB
   recordings with both `lowlevel_numeric` and `lowlevel_vectors`. It normalises
   artist/title like `data.transitions.sources.resolve`, drops empty keys,
   accepts keys unique across the full MusicBrainz index, and accepts ambiguous
   keys only when embeat `release_year` equals the recording's MusicBrainz year.
   Stripped-title / first-artist passes are not used: they added <1% with lower
   precision.

```sh
uv run --project data python -m data.tags.resolve_artist_title \
    --embeat ~/spica-cache/spica/embeat \
    --exclude tables/spotify_tags_250k.npz \
    --out tables/artist_title_matches.parquet

uv run --project data python -m data.tags.build_spotify \
    --embeat ~/spica-cache/spica/embeat \
    --isrc-map data/data/mb/isrc_map.parquet \
    --artist-title tables/artist_title_matches.parquet \
    --meta prep_46/meta.json --tracks data/data/output/tracks.parquet \
    --out tables/spotify_tags.npz
```

Use the transitions prep meta that matches the published `rxavier/spica-ranker`
(`prep_46/meta.json` for clean_v3): lowlevel features are standardised with its
`median-q84q16-v1` stats, so raw AcousticBrainz descriptors map to the same
normalised inputs in both models. Vector stats from the same meta are carried
through `add_vectors --meta` into the checkpoint config.

Drop `--exclude` for a full rebuild; `build_spotify.py` keeps ISRC matches over
artist/title matches for the same MBID. The chosen source is stored as
`match_method` (`isrc`, `artist_title_unique`, `artist_title_year`) in the npz
and exported to `tracks.parquet`; `export_table.py` also records per-method
counts overall and by split in `meta.json`. Leave-ISRC-out validation on the
273,981-row ISRC table measured 97.3% same-MBID precision for unique keys and
91.8% for year-gated ambiguous keys.

`build_spotify.py` joins `GD-Studio/embeat_45m_spotify_tracks` (45M rows / 9.5 GB,
keyed by ISRC) to the MusicBrainz ISRC map, then attaches the 377 AB features.
Targets: valence, energy, danceability, instrumentalness, acousticness,
speechiness, liveness, tempo, loudness. The shipped tagger drops `liveness`,
`tempo`, and `speechiness`: not relevant to Spica and weak in metrics
(`train_spotify.py --drop-targets liveness,tempo,speechiness`).

The tagger that ships also reads the 133 AB vector means. `add_vectors.py` joins
them by MBID (raw values; the trainer standardises the block with train-split
stats and carries those stats into the checkpoint):

```sh
uv run --project data python -m data.tags.add_vectors \
    --tags tables/spotify_tags_250k.npz \
    --vectors ab/lowlevel_vectors.parquet \
    --meta prep_46/meta.json \
    --out tables/spotify_tags_250k_vec133.npz
```

## Measured (ISRC-only baseline)

```
MBIDs with Spotify labels (embeat ∩ MB ISRC map)   4,043,263
  already have AB lowlevel                            273,981  (6.8%)
AB lowlevel coverage of the uncached (sample)              27.6%
```

## Rejected sources

- **MSD Last.fm tags**: 505k tagged tracks, name-matched into the corpus, but the
  labels train at chance (mean AUC .497; best single feature .53) and the dataset
  documents song/track matching errors.
- **MTG-Jamendo expert annotations**: real three-annotator labels, but a
  royalty-free stock-music domain (73% instrumental) and relative, not absolute,
  targets. Dropped once the Spotify join made absolute attributes available.

## Licence

The AcousticBrainz features are CC0. The Spotify-derived targets are not ours to
licence: they come from a third-party dump of Spotify data. Anything published
from this table must say that plainly.
