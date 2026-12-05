# Vibe taggers

Two tabular students over the 377 AcousticBrainz low-level features. No audio,
no streaming features at inference: once the features exist per MBID, scoring is a
matrix multiply.

| script | task | training table | held-out |
|---|---|---|---|
| `train_spotify.py` | 9 continuous Spotify attributes (MSE) | `data/tags/build_spotify.py` | mean R² .648 |
| `train_tags.py` | 9–13 binary axes, masked BCE | `data/tags/build_jamendo.py` (+ MSD, dead end) | mean AUC .858 (Jamendo 9) |

## Spotify student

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

## Jamendo classifier

```
instrumental .955   party .929   aggressive .918   electronic .869
acoustic .848   relaxed .846   danceable .842   happy .785   sad .731
```

The Jamendo labels are vote fractions from the raw three-annotator file, so the
targets are soft on the same 0–1 scale as the Spotify attributes.

## Scoring a library

```sh
python -m train.tagger.score_spotify --tracks library.tsv \
    --meta prep/meta.json --run runs/spotify/student.pt --out library_spotify.tsv
python -m train.tagger.score_library --tracks library.tsv \
    --meta prep/meta.json --run runs/jamendo/tagger.pt --out library_tags.tsv
```

Both fetch AcousticBrainz low-level features by MBID (batched, cached) and never
touch audio.

## Caveats

- `tempo` and `liveness` are not usable (estimator disagreement, R² ≤ .31).
- Spotify's `instrumentalness` is conservative: post-rock sits around .66, and
  only ~25% of a prog/post-rock library clears .5. Threshold by quantile.
- The Jamendo classifier carries a stock-music prior (73% instrumental, 12%
  aggressive on its own test set). Its rankings are good; its absolute thresholds
  are not.
