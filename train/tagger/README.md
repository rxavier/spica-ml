# Tag student

A tabular regressor over the 377 AcousticBrainz low-level features, trained on
Spotify's audio attributes. No audio, no streaming features at inference: score a
track from its features and a matrix multiply does the rest.

| script | task | table |
|---|---|---|
| `train_spotify.py` | 9 continuous attributes (MSE) | `data/tags/build_spotify.py` |
| `score_spotify.py` | score a library, fetching AB features by MBID | — |
| `ab.py` | batched AB low-level fetch + flatten | — |

## Held-out

273,981 recordings, artist-grouped 80/10/10:

```
energy           R² .887   r .942
acousticness     R² .923   r .961
danceability     R² .820   r .906
loudness         R² .799   r .894
valence          R² .751   r .867
instrumentalness R² .744   r .863
speechiness      R² .655   r .810
liveness         R² .353   r .595   weak
tempo            R² .226   r .476   weak (AB and Spotify estimate differently)
```

Mean R² .684, up from .681 without the vector block. The block pays off where the
scalar low-level surface is weakest: instrumentalness +.032 and acousticness +.011
(paired p<.001), against −.002 danceability and −.007 tempo.

At 165,502 recordings the mean R² was .648; doubling the AB coverage moved the
weak axes most (speechiness +.073, liveness +.052, instrumentalness +.048).

## What was tried

| change | effect |
|---|---|
| **133 vector means beside the 377 scalars** (adopted) | mean R² .681 → .684; instrumentalness +.032, acousticness +.011, danceability −.002, tempo −.007 |
| hidden 1024 (0.92M params) | mean R² .678 — overfits |
| hidden 2048 (3.1M params) | .672 — overfits more |

Train loss falls from .431 to .289 while validation R² plateaus at .680 around
epoch 30 and drifts down after 60. The ceiling is label noise, not capacity: a
0.33M MLP matches a 9-model GBDT.

## Scoring

```sh
python -m train.tagger.score_spotify --tracks library.tsv \
    --meta prep/meta.json --run runs/spotify/student.pt --out library_spotify.tsv
```

The fetcher batches 25 MBIDs per request against the AcousticBrainz API and
caches in SQLite, so a rerun is free.

## Caveats

- `tempo` and `liveness` are not usable (estimator disagreement, R² ≤ .31).
- Spotify's `instrumentalness` is conservative: post-rock sits around .66, and
  only ~25% of a prog/post-rock library clears .5. Threshold by quantile.
- The 0–1 targets can predict slightly outside their range; clip at inference.
