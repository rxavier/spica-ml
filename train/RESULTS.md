# Run leaderboard

Pooled evaluation, 257 candidates, test split, chance **0.0039**. All numbers are
on the `prep_v2` arrays (HF dataset revision `v2`), trained on `kexp deezer` only.

**Historical:** these were measured before The Current was dropped from the
dataset and before the `dataset/` tree was reorganised. The current dataset has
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
