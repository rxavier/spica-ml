# Run leaderboard

## AB vector blocks, December 2026: harmonic neutral, timbre a seed-dependent gain

The scalar flattening keeps ~10 statistics per descriptor and drops every vector.
Two blocks were built from the cache (`data/common/ab/lowlevel_vectors.py`) and fed
as a separate encoder input (`--use-vectors`), leaving the 377-dim path untouched.

- **Harmonic** (hpcp + thpcp, 72 dims): no gain on val R@1.
- **Timbre** (mfcc, gfcc, barkbands, erbbands, melbands means, 133 dims): two
  seeds, soft-label objective, identical prep and code:

  | run | full-val R@1 | succ hit@1 | hit@10 | hit@32 | hit@100 | median rank | p_better |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | base s0 | .0788 | .0338 | .1000 | .1638 | .2475 | 24,487 | .843 |
  | base s1 | .0803 | .0400 | .1013 | .1750 | .2587 | 23,896 | .851 |
  | timb s0 | .0814 | .0375 | **.1288** | **.2025** | .2725 | 26,825 | .851 |
  | timb s1 | .0834 | .0400 | .1100 | .1762 | **.2787** | 21,639 | .859 |

  Means: full-val R@1 .0796 → .0824 (+3.5%), hit@10 .101 → .119, hit@32 .169 →
  .189, hit@100 .253 → .276, median rank unchanged (24,192 → 24,232).

**The effect is seed-dependent.** A paired bootstrap over the same 800 rows gives
s0 +2.4/+4.4/+2.7 pp on hit@10/32/100 with intervals excluding zero, and s1
+0.7/+0.3/+1.9 pp with intervals including zero. So the honest statement is "the
timbre block probably helps, with an effect size between nothing and +25%
depending on the seed"; two seeds cannot settle it. Not adopted yet.

**Retracted (same day, twice).** Earlier versions of this entry claimed the timbre
block "wrecks library-scale ranking" (hit@1 .0425 → .0163) and then that it was
"a small consistent win". Both were wrong for the same reason: the evaluation
encoded the context without the vector block while encoding candidates with it.
Fixing that exposed three further defects in my own changes — `succ hit@1` was
arithmetically impossible after a tie-handling edit (rank counted `>=`, so rank 0
could never occur), `rank_library` blocked all 87k OOV-artist tracks on every row
via a zero sentinel, and `succ_eval` counted the same recording under another
source as a competitor. All fixed; the table above is from the corrected code.

**Reporting correction.** The `.0826/.0824/.0837/.0859` quoted mid-session are the
20k-row model-selection subsample, not val. The full-val numbers are the ones
above, and they are 4–5% lower.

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
