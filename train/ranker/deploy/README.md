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
track       -> Essentia low-level 377 + vector block 133 + year -> 256-d vector
               (shared encoder, no context: the catalogue is encoded once)
recent 6    -> + positional embeddings -> 2-layer transformer -> mean summary
candidate   -> cross-attention over the context tokens
score       = MLP([candidate, summary, candidate * summary])
```

1.78M parameters. No optional branches beyond the vector block: the checkpoint, the
code and the config carry only what this model uses.

The vector block is 133 Essentia **vector** means that the scalar flattening used to
throw away: `mfcc`, `gfcc`, `barkbands`, `erbbands`, `melbands` (13 + 13 + 27 + 40 +
40). They are ordinary acoustic descriptors, not learned classifiers. Trained with a
multi-positive objective: each context is scored against every positive in the batch,
and every recorded successor of the same anchor present in the batch also receives
target mass, so other real continuations are not treated as wrong answers.

The 71 Essentia high-level classifier probabilities are **not** an input. Dropping
them costs 1.4% relative validation R@1 (.0812 vs .0823 on identical rows), i.e. noise,
and it removes the Gaia/SVM stage from the analyzer entirely.

## Inputs

| key | shape | notes |
|---|---|---|
| `lowlevel` | 377 floats | Essentia numeric low-level descriptors, raw units, order in `config.json:lowlevel_columns`; standardised here with the shipped mean/std and clipped to ±10 |
| `vectors` | 133 floats | Essentia vector means, raw units, order in `config.json:vector_columns` (mfcc, gfcc, barkbands, erbbands, melbands); standardised with the shipped mean/std. **Required** by this model; a model with `vector_dim: 0` in its config does not take it |
| `year` | int | earliest MusicBrainz official release year; `0` = unknown, encoded as `[z, known]` |

## Usage

```python
from spica_ranker import SpicaRanker

ranker = SpicaRanker.from_pretrained("rxavier/spica-ranker")

context = [{"lowlevel": [...], "vectors": [...], "year": 1998}, ...]  # oldest first
candidates = [{"lowlevel": [...], "vectors": [...], "year": 2001}, ...]

scores = ranker.score(context, candidates)     # [n_candidates]
best = candidates[int(scores.argmax())]
```

The candidate embedding is context-free, so a library can be encoded once and only
the head re-run per query — a 256×256 projection and one matmul over the catalogue.

## Feature provenance (non-negotiable)

Every feature a deployed model scores must come from **the local analyzer, extracted
from the library's own audio**, in one uniform pass. Never populate production
features from the AcousticBrainz cache or from any other pre-existing submission,
even when the recording is present there: AB vectors describe a different file
(another rip, master or encoding), the model treats that as drift, and mixing
sources is measurably worse than computing everything locally. The AB corpus exists
to *train* the model; the analyzer exists to *serve* it.

## Numpy

`numpy_runner.py` is the same forward pass with no torch and no onnxruntime: it reads
`model.safetensors` and `config.json` directly and implements the encoder, the context
transformer and the attention head in numpy. Spica uses this path, so the analysis
worker does not have to carry torch just to score.

```python
from numpy_runner import Ranker, fetch

ranker = Ranker.load(fetch("~/.cache/spica-ranker"))
emb = ranker.encode(lowlevel, year)             # (n, 377) -> (n, 256)
scores = ranker.score(context_emb, cand_emb)    # (1-6, 256), (n, 256)
```

Parity with the torch module: max abs error ~3e-6.

## Evaluation

Pooled 256-candidate evaluation on a held-out, source-split validation set
(169,670 rows); chance is 1/256 = .0039.

| | R@1 |
|---|---:|
| random | .0039 |
| Essentia cosine to the context | ~.01 |
| **this model** | **.0812** |
| macro average over sources | .0660 |

Per source, in validation rows:

```
kexp .1004   nts  .1153   bbc1 .0878   deezer .0768
wxyc .0480   abc  .0393   bbc6 .0333   bbc2   .0275
```

By context length: one track .0667, two .0887, three or more .1165. Cold-start rows
(no play history for the anchor) .0726, warm .0818, track-disjoint .1288.

Against the whole catalogue (403,219 recordings, production filters applied, 2,000
rows), `hit@1k` is **13.9%** with a median rank of 24,571 and `p_better` .836 (the
chance the positive outscores a random catalogue track). Ranks are large because the
catalogue is large; the same model scores .1482 at 256 candidates, .3488 at 32.

Ranked against every continuation the corpus observed for an anchor (median 12 per
anchor): `hit@1 2.75%`, `hit@10 8.90%`, `hit@32 14.9%`, `hit@100 24.8%`. A plain
cosine over the 71 high-level dims scores 2.65%, 2.95%, 3.35% and 4.45% on the same
sets, and over all features 2.85%, 3.20%, 4.25% and 6.45%. This metric is sensitive
to the corpus — the answer sets and the candidate pool both move with it — so compare
it within one build, never across builds.

## What was tried

All on the same corpus, selected on validation R@1:

| change | effect |
|---|---|
| drop year | −33% |
| drop low-level features | −25% |
| drop the 71 high-level classifier dims | −1.4% (.0812 vs .0823, identical rows): noise |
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
- **Feature provenance.** Trained on AcousticBrainz low-level features as published
  (crowd submissions from arbitrary audio). Computing the same descriptors locally
  with the same Essentia binary reproduces them closely; audio encoding is the main
  source of variance.
- It ranks; it has no notion of a listener's taste beyond the supplied context.

## Training data

7,454,667 transitions / 403,219 recordings with features from KEXP, Deezer
playlists, BBC 6 Music / Radio 1 / Radio 2, WXYC, ABC Triple J and NTS (1,833
shows, 76,048 episodes). In-batch negatives (512 per step)
with false-negative guards: own positive, duplicates, recorded successors within 6
plays, and candidates at Essentia cosine > 0.90 to the context.

## License

MIT.
