---
license: mit
library_name: pytorch
tags:
  - music
  - recommendation
  - acousticbrainz
  - ranker
---

# Spica next-track ranker

Ranks candidate tracks as the continuation of what has been playing. Given up to six
recent tracks, it scores every candidate and the highest score is the pick. Trained
on 5.37M observed transitions from seven radio/playlist sources.

This is the model behind Spica's transition ranker, not a generative model: it does
not produce audio or text, only a score per candidate.

## Architecture

```
track  -> TrackEncoder(AB 71 + lowlevel 442 + year) -> 256-d vector
          (shared weights, context-free: the catalogue is encoded once)
recent 6 tracks -> + positional embeddings -> 2-layer transformer -> mean summary
candidate x {context tokens} -> cross-attention
score = MLP([candidate, summary, candidate * summary])
```

2.96M parameters. Artist and genre inputs exist in the schema but are **disabled**
in this checkpoint (`use_artist=false`, `use_genre=false`); the encoder ignores them.

## Features (AcousticBrainz contract)

| input | shape | notes |
|---|---|---|
| `ab` | 71 floats | AB high-level classifier probabilities, order in `config.json:ab_names` |
| `lowlevel` | 442 floats | AB numeric low-level descriptors, raw units, order in `lowlevel_columns`; the loader standardises with the shipped mean/std and clips to ±10 |
| `year` | int | earliest MusicBrainz official release year; `0` = unknown, encoded as `[z, known]` |
| `genre` | 65 bytes | optional 512-bit bitmap + 2 flags (unused by this checkpoint) |
| `artist` | str | optional normalised name (unused by this checkpoint) |

## Usage

```python
from spica_ranker import SpicaRanker

ranker = SpicaRanker.from_pretrained("rxavier/spica-ranker")

context = [{"ab": [...], "lowlevel": [...], "year": 1998}, ...]   # most recent last
candidates = [{"ab": [...], "lowlevel": [...], "year": 2001}, ...]

scores = ranker.score(context, candidates)     # [n_candidates]
best = candidates[int(scores.argmax())]
```

The candidate embedding is context-free, so a library can be encoded once and only the
head re-run per query (a 256×256 projection and one matmul over the catalogue).

## Evaluation

Pooled 256-candidate evaluation on a held-out source-split validation set (109,596
rows); chance is 1/256 = .0039.

| | R@1 |
|---|---:|
| random | .0039 |
| AB cosine to the context | ~.01 |
| **this model** | **.0806** |

The pooled number is flattered by a few rows whose answer is another track by the
artist that just played (6.9% of rows, R@1 .309 there). On the 93% where the next
track is a different artist the model scores **.0637** — that is the honest figure,
and it is the one relevant to production, which never repeats an artist.

Against the whole catalogue (234,412 recordings, production filters applied):

```
model       hit@32  0.86%   hit@1k 11.4%   median rank 17.5k
AB cosine   hit@32  0.05%   hit@1k  2.0%   median rank 77k
```

Scored against every continuation the corpus observed for an anchor (median 12 per
anchor), rather than only the one that happened: `hit@1 2.05%`, `hit@32 13.1%`,
versus AB cosine `hit@1 1.0%`, `hit@32 1.75%`.

## Known limitations

- **Artist repeats.** Given the whole catalogue, 59% of the model's top picks are by
  an artist already in the context, against 7% in the data. Production filters those
  before ranking; the metrics above are already under that filter. Attempts to train
  the behaviour away with same-artist negatives cost 30% of different-artist accuracy,
  because AB features fingerprint artists.
- **Exact-match metrics understate it.** The next track is not uniquely determined,
  so R@1 against the one that happened is a lower bound on quality.
- **Feature provenance.** Trained on AcousticBrainz features as published (crowd
  submissions from arbitrary audio). Computing the same features locally with AB's
  extractor reproduces the 71 high-level dims at r ≈ 0.80 against the stored values —
  the same as AcousticBrainz's own self-consistency (r ≈ 0.82) — so locally computed
  features are interchangeable, within that noise.
- Trained on radio/playlist adjacency; it has no notion of a user's taste beyond the
  supplied context.

## Training data

5,370,615 transitions / 2,851,037 recordings from KEXP, Deezer playlists, BBC 6
Music / Radio 1 / Radio 2, WXYC and ABC Triple J. Ranking objective: in-batch
negatives (512 per step) with false-negative guards (own positive, duplicate,
recorded successor within 6 plays, AB cosine > 0.90 to the context).

## License

MIT, same as the training code.
