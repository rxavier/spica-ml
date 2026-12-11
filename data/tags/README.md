# Tag dataset

Training table for the Spotify-attribute student: recording MBID, the 377
AcousticBrainz low-level features, and nine continuous Spotify attributes. Built
without audio: the labels join by ISRC, the features come from the
AcousticBrainz API by MBID.

## Build

```sh
uv run --project data python -m data.tags.build_spotify \
    --embeat ~/spica-cache/spica/embeat --matched tables/matched_isrc.parquet \
    --meta prep/meta.json --tracks data/data/output/tracks.parquet \
    --out tables/spotify_tags.npz
```

`build_spotify.py` joins `GD-Studio/embeat_45m_spotify_tracks` (45M rows / 9.5 GB,
keyed by ISRC) to the MusicBrainz ISRC map, then attaches the 377 AB features.
Targets: valence, energy, danceability, instrumentalness, acousticness,
speechiness, liveness, tempo, loudness.

The tagger that ships also reads the 133 AB vector means. `add_vectors.py` joins
them by MBID (raw values; the trainer standardises the block with train-split
stats and carries those stats into the checkpoint):

```sh
uv run --project data python -m data.tags.add_vectors \
    --tags tables/spotify_tags_250k.npz \
    --vectors ab/lowlevel_vectors.parquet \
    --out tables/spotify_tags_250k_vec133.npz
```

## Measured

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
