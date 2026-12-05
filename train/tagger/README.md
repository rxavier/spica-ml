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

```
energy           R² .870   r .933
acousticness     R² .896   r .947
danceability     R² .808   r .900
loudness         R² .746   r .866
valence          R² .726   r .852
instrumentalness R² .665   r .816
speechiness      R² .588   r .768
liveness         R² .306   r .557   weak
tempo            R² .231   r .481   weak (AB and Spotify estimate differently)
```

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
