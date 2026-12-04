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
on 7.45M observed transitions from eight radio, playlist and DJ-show sources.

This is a ranking model, not a generative one: it produces one score per candidate.

## Architecture

```
track       -> Essentia high-level 71 + low-level 377 + year -> 256-d vector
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

Pooled 256-candidate evaluation on a held-out, source-split validation set
(169,670 rows); chance is 1/256 = .0039.

| | R@1 |
|---|---:|
| random | .0039 |
| Essentia cosine to the context | ~.01 |
| **this model** | **.0823** |
| macro average over sources | .0670 |

Per source, in validation rows:

```
kexp .1021   deezer .0802   bbc1 .0934   bbc6 .0334
nts  .1137   wxyc   .0480   abc  .0415   bbc2 .0235
```

The pooled number is flattered by rows whose answer is another track by the artist
that just played: 7.1% of rows, R@1 .3403 there. On the 93% where the next track is a
different artist the model scores **.0626** — the honest figure, and the one that
matters in production, which never repeats an artist.

Against the whole catalogue (403,219 recordings, production filters applied, 2,000
rows), `hit@1k` is **13.7%** and `hit@32` **1.4%**, with a median rank of 25,110 —
ranks are larger than on the earlier 234k catalogue simply because it is larger;
`p_better` (the chance the positive outscores a random catalogue track) is .839.

Ranked against every continuation the corpus observed for an anchor (median 12 per
anchor): `hit@1 2.75%`, `hit@10 9.0%`, `hit@32 15.5%`; a plain Essentia cosine
scores 1.4%, 2.0% and 1.9% on the same sets, so the model roughly doubles it at rank
1 and is ~8x at hit@32. This metric is sensitive to the corpus — the answer sets and
the candidate pool both move with it — so compare it within one build, never across
builds.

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

7,454,667 transitions / 403,219 recordings with features from KEXP, Deezer
playlists, BBC 6 Music / Radio 1 / Radio 2, WXYC, ABC Triple J and NTS (1,833
shows, 76,048 episodes). In-batch negatives (512 per step)
with false-negative guards: own positive, duplicates, recorded successors within 6
plays, and candidates at Essentia cosine > 0.90 to the context.

## License

MIT.
