# Tag student

A tabular regressor over the 377 AcousticBrainz low-level features, trained on
Spotify's audio attributes. No audio, no streaming features at inference: score a
track from its features and a matrix multiply does the rest.

The shipped model predicts six targets: `valence, energy, danceability,
instrumentalness, acousticness, loudness`. `liveness`, `tempo`, and
`speechiness` are dropped: not relevant to Spica and badly predicted from these
features (R² ≈ .33, .24, .65); removing them also improved every remaining
target.

Train with:

```sh
python -m train.tagger.train_spotify --data spotify_tags_vec133.npz \
    --drop-targets liveness,tempo,speechiness --out runs/spotify
```

| script | task | table |
|---|---|---|
| `train_spotify.py` | 9 continuous attributes (MSE) | `data/tags/build_spotify.py` |
| `score_spotify.py` | score a library, fetching AB features by MBID | — |
| `ab.py` | batched AB low-level fetch + flatten | — |

## Held-out

702,325 recordings, artist-grouped 80/10/10, six targets:

```
valence          R² .773   r .879
energy           R² .889   r .943
danceability     R² .836   r .914
instrumentalness R² .775   r .880
acousticness     R² .929   r .964
loudness         R² .780   r .883
```

Mean R² **.830** over the six targets. The 9-target model scored .682 after
robust normalisation; dropping `liveness`, `tempo`, and `speechiness` improved
each of the six remaining targets by +0.005 to +0.013.

## What was tried

| change | effect |
|---|---|
| **133 vector means beside the 377 scalars** | helpful; shipped |
| hidden 1024 / 2048 | overfits (test mean R² drops) |
| 400 epochs | no gain over 200 |
| drop `liveness`, `tempo`, `speechiness` | every remaining target +0.005 to +0.013 |

The ceiling is label/feature noise, not capacity: wider models lower train loss
but hurt test R², and more epochs only continue the same overfit tail.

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
