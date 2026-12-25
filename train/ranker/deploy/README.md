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
on 4,213,997 context rows over 1,590,639 source-recording rows (690,174 distinct
MBIDs) from 46 sources (`rxavier/spica-transitions`).

This is a ranking model, not a generative one: it produces one score per candidate.

## Architecture

```
track       -> Essentia low-level 377 + vector block 133 + year -> 256-d vector
               (shared encoder, no context: the catalogue is encoded once)
recent 6    -> + positional embeddings -> 2-layer transformer -> mean summary
candidate   -> cross-attention over the context tokens
score       = MLP([candidate, summary, candidate * summary])
```

1,785,137 parameters. No optional branches beyond the vector block: the checkpoint,
the code and the config carry only what this model uses.

The vector block is 133 Essentia **vector** means that the scalar flattening used to
throw away: `mfcc`, `gfcc`, `barkbands`, `erbbands`, `melbands` (13 + 13 + 27 + 40 +
40). They are ordinary acoustic descriptors, not learned classifiers. Trained with a
multi-positive objective: each context is scored against every positive in the batch,
and every recorded successor of the same anchor present in the batch also receives
target mass, so other real continuations are not treated as wrong answers.

The 71 Essentia high-level classifier probabilities are **not** an input. Dropping
them costs 1.4% relative validation R@1 (.0812 vs .0823 on identical rows in the
earlier build), i.e. noise, and it removes the Gaia/SVM stage from the analyzer
entirely.

## Inputs

| key | shape | notes |
|---|---|---|
| `lowlevel` | 377 floats | Essentia numeric low-level descriptors, raw units, order in `config.json:lowlevel_columns`; standardised here with the shipped centre/scale and clipped to ±10 |
| `vectors` | 133 floats | Essentia vector means, raw units, order in `config.json:vector_columns` (mfcc, gfcc, barkbands, erbbands, melbands); standardised with the shipped mean/std. **Required** by this model; a model with `vector_dim: 0` in its config does not take it |
| `year` | int | earliest MusicBrainz official release year; `0` = unknown, encoded as `[z, known]` |

The lowlevel centre/scale stored in `config.json:lowlevel_mean` / `lowlevel_std`
are robust statistics (median and q84−q16 spread) rather than mean/std: a few
extreme AcousticBrainz values would otherwise collapse heavy-tailed descriptors.
Non-finite cells in kept columns are median-filled; columns are filtered before
imputation.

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

## Numpy

`numpy_runner.py` is the same forward pass with no torch and no onnxruntime: it reads
`model.safetensors` and `config.json` directly and implements the encoder, the context
transformer and the attention head in numpy. Spica uses this path, so the analysis
worker does not have to carry torch just to score.

```python
from numpy_runner import Ranker, fetch

ranker = Ranker.load(fetch("~/.cache/spica-ranker"))
emb = ranker.encode(lowlevel, year, vectors)   # (n, 377), year, (n, 133) -> (n, 256)
scores = ranker.score(context_emb, cand_emb)    # (1-6, 256), (n, 256)
```

Parity with the torch module: max abs error ~3e-6.

## Evaluation

Pooled 256-candidate evaluation on the held-out, source-split validation set
(842,779 rows, 46 sources); chance is 1/256 = .0039.

| | R@1 |
|---|---:|
| random | .0039 |
| Essentia cosine to the context | ~.01 |
| **this model** | **.0779** |
| macro average over sources (≥1k rows) | .0882 |

On the held-out test split (419,180 rows): R@1 **.0756**, hit@10 .2714, NDCG@10
.1600, macro R@1 .0845.

The previous `spica-ranker` checkpoint (`clean_v2`, trained on the 40-source corpus)
scored .0750 on its own rebuilt validation split; this model scores .0779 on the
46-source split (+3.8% relative). Because the validation split changed with the
corpus, that is a corpus-to-corpus comparison rather than an identical-rows test.

Per source, in validation rows:

```
wwfm .318  kpoo .220  kuyi .178  kpr  .169  kkup .161
kcsm .128  wdcb .122  nts  .117  wmbr .115  ktuh .115
ksds .114  kzum .114  wevl .112  wpfw .109  bffm .108
hos  .102  wfmu .097  kexp .096  kbem .096  wemu .087
wuvt .086  wslr .084  ksvr .078  bbc1 .072  wzrd .070
wqsv .066  krcb .064  srf3 .064  wdet .063  virus .060
wrek .059  kuaa .054  wrti .054  wxyc .048  weaa .047
thenorth .045  echoes .040  abc  .034  ksut .033  abcdoublej .032
bbc6 .030  kutx .026  wyep .023  srf1 .021  bbc2 .020
wbgo .015
```

By available history: one track .0707, two .0809, three or more .0967. Cold-start
rows (unseen artist) .0708, warm .0786, track-disjoint .1337.

The training selection used a 60k-row sample and was verified on the full 842k
validation split; the old 20k sample was optimistic by roughly .004 absolute.

## What was tried

Measured across earlier builds of the corpus and selected on validation R@1 (absolute numbers move with the corpus; the direction is what carried over):

| change | effect |
|---|---|
| **multi-positive target over recorded successors** (adopted) | catalogue-wide hit@10 .0848 → .0982, hit@32 .1448 → .1668 on the same rows |
| **timbre vector block, 133 dims** (adopted) | hit@10 .0982 → .1138, hit@32 .1668 → .1850; +3.5% pooled R@1 |
| **release-aware MBID disambiguation** (adopted in this build) | fixes live/compilation/MBID-tiebreak picks; no direct accuracy ablation |
| **robust lowlevel scaling** (adopted in this build) | full-val R@1 flat, hit@10/MRR/NDCG/test slightly higher |
| harmonic vector block (hpcp + thpcp, 72 dims) | neutral |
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
  source of variance. Production must compute features locally from the library's
  own audio, never from a cached AB submission.
- It ranks; it has no notion of a listener's taste beyond the supplied context.

## Training data

4,213,997 context rows over 1,590,639 source-recording rows (690,174 distinct
MBIDs) from 46 sources: KEXP, BBC Radio 1 / 2 / 6 Music, WXYC, ABC Triple J and
Double J, NTS, WMBR, WFMU (full 2000–2026 archive), KSDS, WREK, WPFW, WSLR,
WUVT, Echoes, Hearts of Space, BFFM, SRF 1 / SRF 3 / SRF Virus, NPR Cadence and
Spinitron community stations. Deezer, Jazz24 and The Current were excluded.
In-batch negatives (512 per step) with false-negative guards: own positive,
duplicates, recorded successors within 6 plays, and candidates at low-level cosine
> 0.95 to the context. Year is missing for 1.9% of rows and encoded as unknown.

## License

MIT.
