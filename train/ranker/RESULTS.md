# Run leaderboard

## Second-order vector dynamics block, December 2026: rejected

Tested the backlogged 133-dim dynamics block beside the current 133 mean dims:
`var` for barkbands (27), erbbands (40), melbands (40) plus the diagonal of the
`mfcc` / `gfcc` covariance matrices (13 + 13), for a combined **266-dim** vector
block. Extracted from the raw AcousticBrainz payload cache (1,075,998 rows;
100% defined, finite and non-negative), `log1p`-transformed before train-split
mean/std scaling and ±10 clipping. The first 133 mean columns' scaling was
identical to `prep_46`.

Prep `prep_46_dyn` (`ll527-vec266-v1`) matched `prep_46` on every non-vector
array: 1,590,639 catalogue tracks, 2,952,038 train / 842,779 val / 419,180 test
rows. Run `clean_v4_dyn266` used the `clean_v3` recipe and seed 0 (4,431,537
parameters, +34,048 for the wider vector input).

Stopped at epoch 18 of 20 once the 60k validation-selection score plateaued at
parity; no full-val/test evaluation was run:

| run | best selection R@1 | NDCG@10 |
|---|---:|---:|
| `clean_v3` (133 mean dims, 20 epochs) | **.0801** | .1647 |
| `clean_v4_dyn266` (133 mean + 133 dynamics, epoch 17/18) | .0798 | **.1663** |

The early epochs led `clean_v3` by 2–3% relative R@1, but the advantage
disappeared as training matured: best R@1 was **−0.4% relative**, while NDCG@10
was +1.0% relative (epoch 17 best-R@1 checkpoint: R@1 .0798 / NDCG@10 .1661;
epoch 18: .0797 / .1663). That fails the consistent-gain gate and is noise-level
at best. Keep the 133-dim mean block; no dataset or model was republished.

## Rebuilt 46-source corpus, December 2026: `clean_v3`

Dataset rebuilt with the six new sources/expansions: WREK, full WFMU archive
(2000–2026), Confessor (WPFW/WSLR), WUVT, Echoes and Hearts of Space; the 46
source plays were re-resolved against the required release-aware
`key_resolution.parquet`. Catalogue: **1,590,639 rows / 690,174 MBIDs** over
46 sources; feature transitions/context **4,213,997** (train 2,952,038 /
val 842,779 / test 419,180); AB parquets **1,075,987 MBIDs**.

Same recipe as `clean_v2` (`d=256`, transformer, soft successors 1.0, timbre
vectors, no artist/genre, batch 512, lr 4e-4, seed 0, 20 epochs). Selected on
the 60k val subsample (best epoch-20 selection R@1 .0801 / NDCG@10 .1647);
full-val and held-out test below.

| run | full-val R@1 | hit@10 | MRR | NDCG@10 | macro R@1 | test R@1 |
|---|---:|---:|---:|---:|---:|---:|
| `clean_v2` (40 sources) | .07501 | .26471 | .14126 | .15683 | .08883 | .07257 |
| **`clean_v3` (46 sources)** | **.07786** | **.27503** | **.14624** | **.16301** | .08818 | **.07563** |

Held-out test: hit@5 .18980, hit@10 .27140, MRR .14351, NDCG@10 .15999
(`clean_v2`: .18123 / .25979 / .13798 / .15306). Full-val/test R@1 gains are
+3.8% / +4.2% relative. Macro R@1 over the source set is slightly lower on val
(.08818 vs .08883; 43 vs 38 sources reported) and +1.1% relative on test
(.08445 vs .08350; 41 vs 37 sources).

Published: model `rxavier/spica-ranker` @ `5fb2f96a993d359e9f007bb449ba40f476190bb7`
(1,785,137 parameters; Torch/numpy parity max abs error 3.8e-6); dataset
`rxavier/spica-transitions` @ `fb277fbe2cbcab5daa20809639dd398fe284a4e8` (all
four Parquet files + card, 3.28 GB; remote LFS SHA-256 verified against the build).

## Rebuilt 40-source corpus, December 2026: `clean_v2`

The dataset was rebuilt after dropping Deezer/Jazz24, removing NTS placeholders,
disambiguating ambiguous MusicBrainz keys with release metadata, backfilling AB
for newly resolved MBIDs, removing folded remix mappings, and making year
MusicBrainz-only. Catalogue: 1,299,103 rows / 599,541 MBIDs over 40 sources;
context: 2,567,166 train / 733,242 val / 364,303 test.

Two runs used the adopted recipe (`d=256`, transformer, soft successors 1.0,
timbre vectors, no artist/genre, batch 512, lr 4e-4, seed 0, 20 epochs). The
first used mean/std lowlevel scaling; the second uses robust median/q84-q16
scaling after dropping columns before median fill (`prep_clean2`).

| run | prep | full-val R@1 | hit@10 | MRR | macro R@1 | test R@1 |
|---|---|---:|---:|---:|---:|---:|
| `main42` (old checkpoint, new val) | `prep_clean2` | .0669 | .2406 | .1283 | .0778 | — |
| `clean_v1` | `prep_clean` | .0750 | .2631 | .1408 | .0881 | .0721 |
| **`clean_v2`** | `prep_clean2` | **.0750** | **.2647** | **.1413** | **.0888** | **.0726** |

The same new-val comparison is the honest one: the old model trained on the
previous 42-source corpus scores .0669 on the rebuilt val, while `clean_v2`
scores .0750 (+12.1% relative). `clean_v1`'s older .0941 came from the old
464k-row val split and is not comparable. Robust scaling gives small consistent
gains in hit@10/MRR/NDCG/macro and test, while full-val R@1 is flat. Note the
20k selection sample was optimistic (`clean_v1` .0798 vs full .0750), which is
why this run moved to 60k selection rows.

## Validation loss, December 2026: aligned with the objective

The logged per-epoch `val loss` used to be a one-hot in-batch cross-entropy while
training optimised soft multi-positive targets: it counted the soft objective's
valid answers as errors and rose while pooled R@1 climbed (5.85 -> 5.90 while R@1
went .073 -> .0975 on the 42-source retrain), and it was not comparable with the
train loss either. `evaluate_loss` now builds the same soft target as the training
loop. Runs logged before this change carry the one-hot surrogate number; do not
compare the two.

## Vector block and objective, December 2026: both adopted

Three models on one prepared corpus (`prep_v9`, schema `ab71-v2`), same rows,
same device, same code, 5,000 paired val rows. "Deployed" is the released
configuration: 377 lowlevel scalars, hard one-hot target.

| model | succ hit@1 | hit@10 | hit@32 | hit@100 | full-val R@1 |
|---|---:|---:|---:|---:|---:|
| 377, hard target (deployed) | .0278 | .0848 | .1448 | .2304 | .0795 |
| 377, soft target | .0308 | .0982 | .1668 | .2492 | .0788 |
| 377 + timbre, soft | **.0362** | **.1138** | **.1850** | **.2736** | **.0814** |

Against the deployed configuration: **hit@10 +2.9 pp (+34% relative)**, hit@32
+4.0 pp (+28%), hit@100 +4.3 pp (+19%), hit@1 +0.84 pp (+30%). Soft labels supply
about half of it (.0848 → .0982), the timbre block the other half (.0982 → .1138),
and they stack. Val R@1 is flat across all three, which is why it never showed.

Paired bootstrap, seed 0 vs the same seed's baseline: hit@10 +1.56 pp
[+0.76, +2.34], hit@32 +1.82 [+0.90, +2.70], hit@100 +2.44 [+1.50, +3.36]. Seed 1
(same comparison against its own baseline): +2.20 [+1.36, +3.02], +2.18
[+1.24, +3.10], +2.32 [+1.42, +3.26]. Six of eight intervals exclude zero; the two
that do not are `hit@1` on one seed.

The timbre block is `mfcc`, `gfcc`, `barkbands`, `erbbands`, `melbands` means
(133 dims) recovered by `data.common.ab.lowlevel_vectors` and fed through the
optional encoder block (`--use-vectors`). The harmonic block (hpcp + thpcp, 72
dims) was tried first and showed no gain.

**Retractions.** Three earlier versions of this entry were wrong. The first
claimed the timbre block "wrecks library-scale ranking" (hit@1 .0425 → .0163);
the second claimed "a small consistent win"; and a mid-session report quoted
`.0826/.0824/.0837/.0859` as val R@1 when those are the 20k-row selection
subsample (full val is 4–5% lower, as tabulated above). Causes, in order: the
evaluation encoded the context without the vector block while encoding candidates
with it; the split arrays held raw vectors while the pool array was standardised;
`succ hit@1` was arithmetically impossible after a tie-handling edit; and
`rank_library` blocked all 87k OOV-artist tracks on every row through a zero
sentinel. All fixed before the numbers above were produced.

## Soft multi-positive targets, December 2026: adopted

The one-hot target says the row's historical next track is the only right answer,
but the corpus usually records several continuations per anchor (median ~11).
`--soft-successors w` puts weight 1 on the row's positive and `w` on every
recorded successor of its anchor that is in the batch, renormalised per row: the
other real continuations stop being negative labels.

Matched runs on `prep_v9`, `lr 4e-4`, 20 epochs, patience 3, d=256 transformer, no
artist/genre, seeds 0/1/2:

| arm | val R@1 (mean) | hit@1 | hit@10 | hit@32 | hit@100 |
|---|---:|---:|---:|---:|---:|
| one-hot | **.0836** | .0291 | .0887 | .1571 | .2375 |
| soft (w=1.0) | .0827 | **.0387** | **.1021** | .1625 | **.2541** |

Paired on identical rows (seed 0 vs seed 0, 800 rows, McNemar exact): hit@1
.0262 → .0425, 16 wins / 3 losses, **p = .0044**; hit@100 .2338 → .2562,
p = .039; hit@10 and hit@32 unchanged (p = .36/.46). So the gain is in putting a
recorded continuation at the very top — the deployed question — not in widening
the candidate set. Exact-match R@1 is unchanged (the seed-0 deficit was noise:
seeds 1 and 2 scored .0832 and .0831).

Caveats: 800 val rows, one seed pair in the paired test, and the baseline's own
seed spread is ±.004 on hit@1, so treat +33% as the mean over three seeds rather
than a precise constant.

## Expanded corpus: `runs_v9`, December 2026

`prep_v9`: **403,219 recordings**, 599,485 train / 169,670 val / 84,043 test, eight
sources. Two things happened since `runs_v8`: the MusicBrainz resolution keys were
fixed (a regex normalised before lowercasing, so uppercase letters became spaces and
1.8M track rows never resolved), and ABC, WXYC and NTS were completed. Same
architecture and flags as `strict-final`.

| run | corpus | val R@1 | macro |
|---|---|---:|---:|
| **v9** | expanded (403k recordings, 853k rows) | **.0823** | **.0670** |
| **v9-nohl** | v9 with the 71 high-level dims dropped (released) | .0812 | .0660 |
| strict-final | old corpus (234k), scored on the new val | .0752 | .0576 |

Paired over the same 169,670 rows: **+0.0072, z = +12.1**. Every source improves,
with the added ones gaining most: ABC .0280→.0415, Radio 1 .0652→.0934,
NTS .0997→.1137, WXYC .0406→.0480, KEXP .0981→.1021.

Validation, per source: kexp .1021 · nts .1137 · bbc1 .0934 · deezer .0802 ·
wxyc .0480 · abc .0415 · bbc6 .0334 · bbc2 .0235. Different-artist rows only
(92.9% of rows): **.0626**, against .0567 for `strict-final` on the same rows.
Library scale: `hit@1k` **13.7%**, `hit@32` **1.4%**, `p_better` .839 over the
403,219-recording catalogue.

`v9-nohl` is `v9`'s exact command with the 71 high-level dims removed. That block
was never ablated before — the earlier tables only tested year and low-level. On the
same 169,670 rows it scores **.0812** against .0823 (−1.4% relative), and the
per-source deltas go both ways: bbc2 +18%, nts +1.2%, bbc6 flat, kexp −1.7%,
deezer −3.9%, abc −5.1%, bbc1 −5.7%. On that evidence the block is worth nothing
measurable, and removing it removes the whole Gaia/SVM stage: 18 AcousticBrainz
classifiers, their non-commercial weights, ~9 s of chain loading and ~80 ms per
track. **`v9-nohl` is the released model.**

The 71 dims stay in the dataset and in `prep_v9`: they cost nothing to ship, the
false-negative guard still uses them as a duplicate filter, and other work may want
them. They are simply no longer model input.

## Previous corpus: `runs_v8`, December 2026

`prep_strict` (no holes): 234,412 recordings, **385,975 train** / 109,596 val /
53,844 test rows, seven sources. Every run below is `d_model 256`, 2-layer context
transformer, batch 512, `--no-artist --no-genre`, selected on **val** R@1; test was
touched only for the published model. Pooled 256 candidates, chance .0039.

| run | what changed | val R@1 | macro R@1 |
|---|---|---:|---:|
| **strict** | — (442 low-level dims) | **.0806** | **.0475** |
| **strict-final** | clean feature set, 377 dims (published) | .0794 | .0471 |
| strict-chop-cos | + `--ctx-chop 0.5 --min-neg-cos 0.85` | .0815 | .0469 |
| strict-chop | + `--ctx-chop 0.5` | .0812 | .0469 |
| min-ctx-2 | drops single-track contexts | .0758 | .0414 |
| ipw05 | `--ipw-beta 0.5` (holes prep) | .0830 | .0474 |
| cos85 | `--min-neg-cos 0.85` (holes prep) | .0847 | .0475 |
| b1024 | batch 1024, 40 epochs (holes prep) | .0845 | .0480 |
| src-kd | `--sources kexp deezer` (holes prep) | .0857 | .0445 |
| no-lowlevel | drops the 442 lowlevel dims | .0565 | .0374 |
| no-year | drops the year input | .0505 | .0294 |

`strict-final` drops the 150 low-level columns that are undefined, constant,
file-provenance, degenerate or bit-identical (`train/lowlevel_dropped.csv`); against
`strict` the difference is .0794 vs .0806, paired z = -1.65 — not significant, and
the columns carry no information, so the published model uses the clean 377.

Read the clean-prep runs first. `ctx-chop` and `cos85` are **noise** there — paired
per-row tests give +0.0006 (z=0.90) and +0.0004 (z=1.00), not the +7–13% they showed
on the holes prep, where they were repairing hole-induced long contexts. The
holes-prep numbers in the middle block are confounded: those runs trained on 559,881
rows including 174k rows whose context skips an unlisted track, and that build costs
≈7.6% against the same checkpoint evaluated on the strict catalogue (.0749 vs .0806).

The two inputs that matter are **year** (−33%) and **lowlevel** (−25% on this corpus,
far more than the ~5% measured on the old one).

### The pooled number flatters the model

6.9% of validation rows have a positive by an artist already in the context, and
those rows are 5× easier (R@1 .309 vs .064). Production filters artist repeats, so
the honest figure is the different-artist slice:

| | overall | artist-repeat rows | different-artist rows |
|---|---:|---:|---:|
| strict | .0806 | .3093 (n=7,542) | **.0637** (n=102,054) |
| strict-randnegs (control) | .0770 | .2596 | .0635 |
| strict-artnegs | .0528 | .1692 | .0442 |

### Library scale (no preselection)

Whole catalogue, 234,412 recordings, context tracks and already-heard artists
excluded, 2,000 rows:

| | hit@32 | hit@1k | median rank |
|---|---:|---:|---:|
| model | 0.86% | 11.37% | 17,492 |
| AB cosine (71) | 0.05% | 1.99% | 77,121 |
| random | 0.014% | 0.44% | 113,482 |

Ranked against **every observed successor** of the anchor (median 12 per anchor,
from the training split) instead of the single historical positive: `hit@1 2.05%`,
`hit@10 6.90%`, `hit@32 13.10%`, `hit@100 23.10%`, against AB cosine 1.00 / 1.20 /
1.75 / 4.05%. Held out (successor sets from val, own positive dropped): `hit@1
0.45%`, `hit@32 4.98%`.

### Negative results, kept so they are not retried blind

- **Holes** (`SPICA_MAX_MISSING=1`, train only): +174k rows, longer contexts, and
  −7.6%. Not adopted.
- **Same-artist negatives** (`--artist-negs`): fixes the 59% artist-repeat top-1
  (down to 4.8%) but costs 30% of different-artist R@1 (.0637 → .0442). AB features
  fingerprint artists (same-artist cosine .38 vs .02 random, artist retrieval top-1
  35%), so penalising repeats penalises similarity. The `--random-negs` control
  (.0635) shows the cost is the artist rule, not the extra candidates.
- **ID-teacher distillation, stage 1 (December 2026): FAILED the transfer gate.**
  A PPMI+SVD teacher over the full assembled graph (3.9M pairs, 425k nodes after a
  degree floor, d=128) was distilled into the content encoder by embedding regression
  on 269,642 catalogue tracks (256,065 train / 13,577 held-out, grouped by recording
  mbid). Held-out cosine to the teacher plateaus at **0.340** (best 0.3404, epoch 54;
  100 epochs, curve flat after), against a 0.4 gate. Acoustics explain about a third
  of the teacher's structure; the rest is not predictable from the 377 low-level
  scalars. Do not retry without new content features (Workstream B: key/HPCP/MFCC
  vectors) or a cleaner teacher. For reference the teacher's own pooled-256
  successor R@1 is .246 (optimistic: its edges include val sequences), against .148
  for the released content model.
- **Anchor delta** (`--anchor-delta`, candidate−anchor raw features): −0.0024,
  paired z = −3.32. The head already had the interaction.
- **Cosine preselection** on AB features offers the true next track in the top 32
  only 0.30% of the time; 0.05–0.22% for `hit@32` under production filters.

### Feature provenance

AcousticBrainz's own extractor (`v2.1_beta2`, "music 1.0") run over library FLACs,
compared with AB's stored lowlevel for the 125 tracks whose duration matches within
0.05 s: per-dim correlation across tracks median 0.86; in the model's z-space 77% of
dims move by under 0.1 sd; the 71 high-level dims agree at mean r 0.80, MAE 0.046 —
against AB's own duplicate-submission ceiling of r ≈ 0.82. Locally computed features
are therefore indistinguishable from another AB submission.

## Historical: `prep_v2`, before The Current was removed

Pooled evaluation, 257 candidates, test split, chance **0.0039**. All numbers are
on the `prep_v2` arrays (HF dataset revision `v2`), trained on `kexp deezer` only.

**Historical:** these were measured before The Current was dropped from the
dataset and before the `data/` tree was reorganised. The current dataset has
no The Current rows, a 36,593-row test split, and needs `prepare` re-run before
anything here can be reproduced.

**Only runs after the candidate-pool fix are comparable.** Before it,
`pooled_scores` drew candidates from the current batch instead of the split,
which deflated every score and made a 20k val sample disagree with the full split
by 2×. Anything measured earlier (including `cos90`'s .0506) is void.

| run | d_model | transformer | lowlevel | batch | epochs | test R@1 | NDCG@10 |
|---|---|---|---:|---:|---:|---:|---:|
| **b512** | 256 | yes | yes | 512 | 20 | **.0415** | **.0989** |
| abl-wide | 256 | yes | no | 256 | 10 | .0410 | .0984 |
| wide-tx | 256 | yes | yes | 256 | 10 | .0403 | .0967 |
| b1024 | 256 | yes | yes | 1024 | 10 | .0398 | .0954 |
| abl-artist128 | 128 | yes | no | 256 | 10 | .0368 | — |
| ref (v3) | 128 | yes | no | 256 | 10 | .0366 | .0900 |
| abl-deep | 128 | yes (4 layers) | no | 256 | 10 | .0366 | .0911 |
| wide-nofx | 256 | no | yes | 256 | 10 | .0342 | .0828 |
| hi-low | 128 | no | yes | 256 | 10 | .0340 | .0826 |
| hi-only | 128 | no | no | 256 | 10 | .0325 | .0797 |
| abl-notx | 128 | no | no | 256 | 10 | .0328 | .0807 |

## What the table says

- **The context transformer is the one component that clearly pays.** At d=256,
  removing it costs 17% (.0410 vs .0342); at d=128, 12%.
- **Width does nothing without attention**: d=128 → d=256 without the transformer
  is .0340 → .0342.
- **Lowlevel features are close to neutral**: +4.6% at d=128 without attention,
  and at d=256 with attention .0403 vs .0410 *without* — inside the noise. They
  are free at inference (the extractor emits them before the classifier chain), so
  they stay, but they are not the lever they looked like.
- **More in-batch negatives help, when matched on updates.** b512 gets the same
  10,000 steps as wide-tx with twice the negatives per step, and gains .0403 →
  .0415. b1024 has 4× fewer updates per epoch and lands at .0398 — not a fair
  comparison at 10 epochs, but it shows the gain is not free.
- Deepening the transformer (4 layers) or widening the artist embedding changed
  nothing.

## Baselines on the same candidate sets

| | test R@1 |
|---|---:|
| chance | .0039 |
| popularity | .0041 |
| AB cosine to the context mean | .0075 |
| best model (b512) | **.0415** |

Popularity sitting at chance is the intended outcome: training rows are
frequency-matched, so a track's marginal play count carries no information.

## Shaped candidate groups

Final-report metric (`train.report`), k=6, chance .167, `wide-tx` checkpoint:

| group | model R@1 | AB cosine R@1 |
|---|---:|---:|
| close (top similarity decile) | .343 | .182 |
| mid | .319 | .174 |
| far | .328 | .188 |
| mixed (2 close, 2 mid, 1 far) | .292 | **.067** |

Cosine is at chance in every single-band group and *below* chance when bands are
mixed, because it always takes the closest candidate. The model does not.
