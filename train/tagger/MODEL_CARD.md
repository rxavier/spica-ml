---
license: other
library_name: pytorch
tags:
  - music
  - tagging
  - acousticbrainz
  - tabular
---

# Spica tagger

Six Spotify audio attributes predicted from the 377 AcousticBrainz low-level
descriptors and the 133-dim vector block (mfcc, gfcc, barkbands, erbbands,
melbands). A tabular regressor: no audio at inference, just the descriptor
vectors and a few matrix multiplies. Both blocks are required.

The predicted targets are `valence, energy, danceability, instrumentalness,
acousticness, loudness`. `liveness`, `tempo`, and `speechiness` are intentionally
omitted: they are not used by Spica and transfer poorly from these features
(test R² ≈ .33, .24, .65 in the 9-target model). Dropping them also improved
every remaining target by +0.005–0.013.

| target | MAE | R² | r |
|---|---:|---:|---:|
{{METRICS}}

Trained on 702,325 recordings (559,703 train / 72,222 val / 70,400 test),
artist-grouped 80/10/10. Targets are Spotify's model outputs, matched to
MusicBrainz recordings by ISRC plus exact artist/title fallback for remaining
AcousticBrainz recordings (see `rxavier/spica-tags`); the features are
AcousticBrainz's CC0 descriptors. Lowlevel features use the same robust
median / q84-q16 standardisation as the matching `rxavier/spica-ranker`
release, and the vector block uses the same train-split mean/std as that
ranker.

## Usage

```python
from spica_tagger import SpicaTagger

tagger = SpicaTagger.from_pretrained("rxavier/spica-tagger")
out = tagger.score([{"features": [...377 raw values...],
                    "vectors": [...133 raw values...]}])
# out[i] is [valence, energy, danceability, instrumentalness, acousticness, loudness]
# (the same order is in config.json:targets)
```

Feature order is `config.json:feature_columns` and `config.json:vector_columns`;
standardisation and target scaling are in the same file, so raw AcousticBrainz
values are all you need. `config.json:dropped_targets` records the three omitted
attributes.

## Numpy

`numpy_tagger.py` is the same forward pass with no torch: it reads
`model.safetensors` directly. Spica uses this path so the analysis worker does not
have to carry torch.

```python
from numpy_tagger import SpicaTagger

tagger = SpicaTagger.load("rxavier/spica-tagger")
out = tagger.score([{"features": [...], "vectors": [...]}])
```

## Licence

Features: CC0 (AcousticBrainz). Targets: Spotify-derived, not licensed for
redistribution by us; this model is published for research use with no licence
granted over the underlying Spotify data.
