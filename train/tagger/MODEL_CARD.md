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

Nine Spotify audio attributes predicted from the 377 AcousticBrainz low-level
descriptors and the 133-dim vector block (mfcc, gfcc, barkbands, erbbands,
melbands). A tabular regressor: no audio at inference, just the descriptor
vectors and a few matrix multiplies. Both blocks are required.

| target | MAE | R² | r |
|---|---:|---:|---:|
{{METRICS}}

Trained on 273,981 recordings, artist-grouped 80/10/10. Targets are Spotify's own
model outputs, joined to MusicBrainz recordings by ISRC; the features are
AcousticBrainz's CC0 descriptors. The vector block lifts instrumentalness
(R² .713 -> .744) and acousticness (.912 -> .923) on the same held-out rows,
which is where the scalar low-level block was weakest. `tempo` and `liveness`
remain weak (R² ≤ .36) and should not be used.

## Usage

```python
from spica_tagger import SpicaTagger

tagger = SpicaTagger.from_pretrained("rxavier/spica-tagger")
out = tagger.score([{"features": [...377 raw values...],
                    "vectors": [...133 raw values...]}])
# out[i] is [valence, energy, danceability, instrumentalness, acousticness,
#            speechiness, liveness, tempo, loudness]
```

Feature order is `config.json:feature_columns` and `config.json:vector_columns`;
standardisation and target scaling are in the same file, so raw AcousticBrainz
values are all you need.

## Numpy

`numpy_tagger.py` is the same forward pass with no torch: it reads
`model.safetensors` directly. Spica uses this path so the analysis worker does not
have to carry torch.

```python
from numpy_tagger import SpicaTagger

tagger = SpicaTagger.load("rxavier/spica-tagger")
out = tagger.score([{"features": [...]}])
```

## Licence

Features: CC0 (AcousticBrainz). Targets: Spotify-derived, not licensed for
redistribution by us; this model is published for research use with no licence
granted over the underlying Spotify data.
