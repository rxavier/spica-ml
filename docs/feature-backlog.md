# Feature backlog

## Vector dynamics block (rejected)

**Status:** tested and rejected, December 2026 — not adopted, not published. See
`train/ranker/RESULTS.md` ("Second-order vector dynamics block"):
best 60k selection R@1 .0798 / NDCG@10 .1663 vs `clean_v3` .0801 / .1647, so
R@1 regressed 0.4% relative while NDCG@10 gained 1.0% relative; early 2–3%
gains faded by late training, failing the consistent-gain gate. Keep the
133-dim mean block.

The current model reads:

- 377 numeric AcousticBrainz lowlevel scalars
- 133 lowlevel-vector **means**: `mfcc` 13, `gfcc` 13, `barkbands` 27, `erbbands` 40,
  `melbands` 40
- year (standardised value + known flag)

The scalar flattener drops list-valued fields, so the vector block recovered only each
family's mean across frames. The AB payload also carries temporal-variation statistics
that are currently unused:

- `barkbands`, `erbbands`, `melbands`: per-band `var`, `dmean`, `dmean2`, `dvar`,
  `max`, `min`, `median` in addition to `mean`
- `mfcc`, `gfcc`: 13×13 `cov` / `icov` matrices alongside `mean`

### Candidate experiment: mean + variance (133 -> 266 dims)

Test one second-order “dynamics” block, symmetric with the current mean block:

- `var` for `barkbands` (`27`), `erbbands` (`40`), `melbands` (`40`) = **107 dims**
- diagonal of `mfcc` / `gfcc` `cov` = **26 dims** (`13 + 13`)

Total new block = **133 dims**. The aim is to give the encoder temporal contrast/dynamics
of the spectral envelope, not just its average. Avoid starting with `dmean`/`dvar`/`min`/
`max` (more dimensions, likely more noise/redundancy). Use robust scaling (or log for
positive variance families) and the existing ±10 clip; check distributions before training.

### Evaluation gate

Train two runs with the same corpus, recipe, and seed(s) on the rebuilt 40-source dataset:
current 133-mean block vs combined 266 mean+variance block. Compare full-val (733k rows)
and held-out test on R@1, hit@10, MRR, NDCG@10, and macro R@1; require a consistent gain
across seeds and no macro/source regression before changing the published catalogue and
model. The scalar-input false-negative guard is unaffected (it uses lowlevel scalars, not
this vector block).

### Known limitation

This does **not** capture within-track head/tail/seam trajectories (intro/outro buildup,
drop points), because the AcousticBrainz aggregates do not expose them. That would need
local feature extraction from audio, which is unavailable for the radio catalogue.
