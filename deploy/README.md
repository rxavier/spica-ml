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
on 5.37M observed transitions from seven radio and playlist sources.

This is a ranking model, not a generative one: it produces one score per candidate.

## Architecture

```
track       -> Essentia high-level 71 + low-level 442 + year -> 256-d vector
               (shared encoder, no context: the catalogue is encoded once)
recent 6    -> + positional embeddings -> 2-layer transformer -> mean summary
candidate   -> cross-attention over the context tokens
score       = MLP([candidate, summary, candidate * summary])
```

1.84M parameters. No optional branches: the checkpoint, the code and the config carry
only what this model uses.

## Inputs

| key | shape | notes |
|---|---|---|
| `highlevel` | 71 floats | Essentia high-level classifier probabilities, order in `config.json:highlevel_columns` |
| `lowlevel` | 377 floats | Essentia numeric low-level descriptors, raw units, order in `lowlevel_columns`; standardised here with the shipped mean/std and clipped to ±10 |
| `year` | int | earliest MusicBrainz official release year; `0` = unknown, encoded as `[z, known]` |

## Usage

```python
from spica_ranker import SpicaRanker

ranker = SpicaRanker.from_pretrained("rxavier/spica-ranker")

context = [{"highlevel": [...], "lowlevel": [...], "year": 1998}, ...]  # oldest first
candidates = [{"highlevel": [...], "lowlevel": [...], "year": 2001}, ...]

scores = ranker.score(context, candidates)     # [n_candidates]
best = candidates[int(scores.argmax())]
```

The candidate embedding is context-free, so a library can be encoded once and only
the head re-run per query — a 256×256 projection and one matmul over the catalogue.

## ONNX

`onnx/ranker.onnx` is the same weights in one self-contained file (7.4 MB, opset 17,
dynamic batch and candidate axes, context length fixed at 6). `onnx_runner.py` needs
only numpy and onnxruntime:

```python
from onnx_runner import SpicaOnnx

ranker = SpicaOnnx.from_pretrained("rxavier/spica-ranker")
scores = ranker.score(context, candidates)
```

Parity with the PyTorch module: max abs error 3e-6. The export is reproducible from
the training repo with `python -m deploy.export_onnx --packed <dir> --out <dir>`.

## Evaluation

Pooled 256-candidate evaluation on a held-out, source-split validation set (109,596
rows); chance is 1/256 = .0039.

| | R@1 |
|---|---:|
| random | .0039 |
| Essentia cosine to the context | ~.01 |
| **this model** | **.0806** |

The pooled number is flattered by a few rows whose answer is another track by the
artist that just played (6.9% of rows, R@1 .309 there). On the 93% where the next
track is a different artist the model scores **.0637** — the honest figure, and the
one that matters in production, which never repeats an artist.

Against the whole catalogue (234,412 recordings, production filters applied):

```
model       hit@32  0.86%   hit@1k 11.4%   median rank 17.5k
cosine      hit@32  0.05%   hit@1k  2.0%   median rank 77k
```

Scored against every continuation the corpus observed for an anchor (median 12 per
anchor) rather than only the one that happened: `hit@1 2.05%`, `hit@32 13.1%`, versus
cosine `hit@1 1.0%`, `hit@32 1.75%`.

## What was tried

All on the same corpus, selected on validation R@1:

| change | effect |
|---|---|
| drop year | −33% |
| drop low-level features | −25% |
| holes in sequences (train only) | −7.6% |
| context truncation augmentation | +0.7%, noise (was repairing hole damage) |
| tighter false-negative guard (cosine 0.85) | noise |
| popularity debiasing (IPW β 0.5) | +10% pooled, but only on rare tracks; drops popular-track accuracy |
| batch 1024, matched updates | neutral |
| training only on KEXP+Deezer | +7% pooled, loses radio sources; macro-neutral |
| same-artist negatives | kills the artist-repeat top-1 (59% → 5%) but costs 30% of different-artist accuracy: Essentia features fingerprint artists, so penalising repeats penalises similarity |
| candidate−anchor deltas | −3%, paired z = −3.3 |
| artist id / genre features | neutral at 256 candidates |
| drop 150 dead/duplicate/provenance low-level columns | neutral: .0794 vs .0806, paired z = -1.65 |
| cosine preselection of candidates | recalls the true next track 0.30% of the time; worse than ranking the library |

## Known limitations

- **Artist repeats.** Over the whole catalogue, 59% of the model's top picks are by
  an artist already in the context, against 7% in the data. Production filters those
  before ranking; the metrics above already apply that filter.
- **Exact-match metrics understate it.** The next track is not uniquely determined,
  so R@1 against the one that happened is a lower bound.
- **Feature provenance.** Trained on AcousticBrainz features as published (crowd
  submissions from arbitrary audio). Computing the same features locally with
  Essentia reproduces the 71 high-level dims at r ≈ 0.80 against the stored values —
  the same as AcousticBrainz's own self-consistency (r ≈ 0.82) — so locally computed
  features are interchangeable within that noise.
- It ranks; it has no notion of a listener's taste beyond the supplied context.

## Training data

5,370,615 transitions / 2,851,037 recordings from KEXP, Deezer playlists, BBC 6
Music / Radio 1 / Radio 2, WXYC and ABC Triple J. In-batch negatives (512 per step)
with false-negative guards: own positive, duplicates, recorded successors within 6
plays, and candidates at Essentia cosine > 0.90 to the context.

## License

MIT.
