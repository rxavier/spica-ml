# Tag dataset

Training table for the vibe taggers: recording MBID, the 377 AcousticBrainz
low-level features, and semantic targets. Built without audio: labels are joined
to MBIDs (by ISRC or artist+title), and the features come from the AcousticBrainz
API by MBID.

## Sources

| builder | labels | join | status |
|---|---|---|---|
| `build_spotify.py` | Spotify's valence, energy, danceability, instrumentalness, acousticness, speechiness, liveness, tempo, loudness | ISRC → MBID (`data/data/mb/isrc_map.parquet`) | **active**, 165,502 recordings |
| `build_jamendo.py` | MTG-Jamendo three-annotator taxonomies (moods, danceability, voice/instrumental) | Jamendo track id → the AcousticBrainz feature dump | **active**, 11,563 tracks |
| `build_msd.py` | MSD Last.fm folksonomy tags | name → MBID index | **dead end**, kept for the record |

`build_msd` produces 15k tagged recordings that train at chance (mean AUC .497,
best single feature .53). The MSD Last.fm dataset documents song/track matching
errors; the labels do not track the audio on the matched recordings.

## Spotify join, measured

```
MBIDs with Spotify labels (embeat ∩ MB ISRC map)   4,043,263
  already have AB lowlevel                            165,502  (4.1%)
AB lowlevel coverage of the uncached (sample)              27.6%
```

`GD-Studio/embeat_45m_spotify_tracks` is 45M rows / 9.5 GB, keyed by ISRC. The
targets are Spotify's own model outputs, not human annotations.

## Licence

The AcousticBrainz features are CC0. The Spotify-derived targets are not ours to
licence: they come from a third-party dump of Spotify data. Anything published
from this table must say that plainly.
