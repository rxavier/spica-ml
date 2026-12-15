# Next-track ranker

Scores candidate tracks against a short listening context. Given 1–6 recently
played tracks, it ranks candidates by how well they continue the session.

Training runs on a GPU; the prepared arrays need a few GB of disk. Nothing here
runs on a small box.

```sh
cd train
uv sync          # torch (cu128), numpy, pyarrow, huggingface_hub
```

| variable | default | what it is |
|---|---|---|
| `SPICA_WORK` | `./work` | scratch root; git-ignored |
| `SPICA_RAW` | `$SPICA_WORK/data` | the published parquet |
| `SPICA_PREP` | `$SPICA_WORK/prep` | prepared arrays |
| `SPICA_RUNS` | `$SPICA_WORK/runs` | checkpoints and results |

Point `SPICA_WORK` somewhere with room for a few GB.

## Data

Input is the published dataset (`rxavier/spica-transitions`): per row a context of up to six
tracks and the positive next track, plus `features/tracks.parquet` — the
catalogue, one row per recording, carrying both AcousticBrainz levels (71
high-level, 527 lowlevel) and the metadata.

The catalogue ships **527** numeric low-level columns; the model is fed **377**.
`prepare` drops five kinds, and records every dropped column with its reason and
the statistic that triggered it in `train/lowlevel_dropped.csv`:

| reason | dropped | rule |
|---|---:|---|
| undefined | 85 | non-finite on 99% or more of the catalogue (key strength, HPCP crest, silence rate), constant after the NaN fill |
| constant | 35 | never varies, so its standardised value is 0 for every track |
| provenance | 3 | bit rate, sample rate, replay gain describe the submitted file, not the music; our own audio shifts them |
| degenerate | 9 | std < 1e-6, below float32 resolution: standardising amplifies rounding noise |
| duplicate | 18 | bit-identical: six bpm-histogram single-peak descriptors are written as max/mean/median/min, so 24 columns hold 6 values |

The published catalogue is not narrowed: it keeps all 527. The high-level block
stays at 71 even though 12 dims are complementary class pairs (`danceable` +
`not_danceable` = 1): 71 is the published Essentia vector and other consumers
expect it.

On the library check (AB's stored features vs ours from the same audio), dropping
those columns leaves the agreement where it was — median |dz| 0.058 in the model's
standardised space, and the 71 high-level dims still at mean r 0.80.

The dataset carries **no negatives**. Mining them is the trainer's job, so the
data stays a description of what was played rather than a sampling policy.

```sh
python -m train.ranker.data.prepare --data-dir data/data/output --prep-dir $SPICA_PREP
python -m train.ranker.data.splits  --prep $SPICA_PREP
```

Years are fed as two values — the standardised year and a "known" flag — because a
row can have no MusicBrainz year, and a placeholder 0 would otherwise arrive at
roughly -140 sigma. The current build fills every year (MB earliest-official, else
the source-reported release year), but the flag stays: imported libraries will have
gaps. `--unknown-year flag` (default) keeps those rows; `--unknown-year drop`
removes them instead.

`prepare` decodes the parquet into memmapped arrays — context and positive, the
catalogue pool, artist/genre vocabularies — in about 10 seconds for the full
dataset (0.9 GB). `splits` adds the cold-start mask, the unseen-track mask and
the artist→OOV remap. Both are disposable: delete and rebuild.

The unseen-track mask became meaningful when the catalogue started keying on
recordings: 18% of test positives are tracks that never appear in training
(2,407 of 36,593 rows are cold-start too). While ids were per play it read 62%,
mostly because the same recording carried a different id in each split.

Reading parquet per training item is not an option: a random row costs ~109 ms
because a row group must be decoded, against 0.011 ms for a memmap slice. The
cache is what makes a shuffled DataLoader possible.

## Training

```sh
python -m train.ranker.train --name main --context-transformer --d-model 256 \
    --soft-successors 1.0
```

One objective: **in-batch negatives** with an optional multi-positive target.
Each context in a batch is scored against every positive in that batch, so all
candidates are real next-tracks and a candidate-only prior (popularity,
typicality) buys nothing. `--soft-successors w` additionally gives target mass
`w` to every recorded successor of the row's anchor that is present in the batch
(weight 1 on the row's own positive, renormalised): the other real continuations
stop being negative labels. This is the adopted objective; see `RESULTS.md`.

The per-epoch validation loss uses the same objective: with `--soft-successors`
it is the soft-target in-batch cross-entropy, so it is comparable with the
training loss and tracks ranking better than a one-hot surrogate. Checkpoints
are still selected on the pooled validation metric (`--select r@1`), the
deployed question.

Three guards stop a candidate being labelled negative when it is a real answer:

| guard | why |
|---|---|
| drop the row's own positive, keep one copy of each duplicate | a duplicate column turns a correct answer into a miss |
| drop candidates that followed the row's anchor within 6 positions in any training row | a set can run Z → A → C → F, so C is a plausible answer for a set ending in A |
| drop candidates at AB cosine > `--min-neg-cos` (0.90) to the context mean or the anchor | otherwise the model can learn "less similar is better", inverting the signal it should learn |

All three are correctness, not accuracy: measured on KEXP rows they mask 0.003% (own positive), 0.3% (duplicates),
0.065% (successor) and ~4.7% (similarity), and turning the similarity guard off
changes test R@1 by less than the noise (.0171 vs .0167). They matter for small
libraries, where anchors and tracks repeat far more than in a radio catalogue.

Model: a shared track encoder (377 Essentia lowlevel scalars + year, no artist
id, no genre, no AB high-level classifiers in the released configuration) → a
pooled context summary → a score head over
`[candidate, summary, candidate * summary]`.

An optional context transformer with candidate cross-attention sits on top
(`--context-transformer`). It is **off by default but worth ~17% of R@1** at
d=256, so the best configuration enables it; see `RESULTS.md`.

| flag | effect |
|---|---|
| `--sources` | restrict training rows; `kexp deezer` is the recommended mix |
| `--soft-successors` | multi-positive target over recorded successors (adopted; 1.0) |
| `--use-vectors` | add the optional AB vector block to the encoder |
| `--seed` | training seed (was hardcoded to 0 before) |
| `--ipw-beta` | weight rows by `1/plays**beta`; flattens the popularity prior |
| `--artist-dropout` | replace artist ids with OOV during training |
| `--artist-remap` | map held-out artists to OOV, for honest cold-start runs |
| `--min-neg-cos` | the similarity guard above |
| `--null-context` | zero the pooled summary (note: with the transformer on, the
  score still cross-attends to the real context tokens, so this is not a true
  context-free null test) |

`--ab-jitter` / `--ab-dropout` were removed with the high-level classifier block;
they only perturbed those 71 dims.

## Optional vector block

The scalar flattening keeps ~10 statistics per descriptor and drops every vector.
`data.common.ab.lowlevel_vectors` recovers the ones that matter as a separate
parquet keyed by mbid:

```sh
python -m data.common.ab.lowlevel_vectors --shard 0 --shards 4   # per shard, then
python -m data.common.ab.lowlevel_vectors --merge                # -> lowlevel_vectors.parquet
```

The block now ships inside the dataset's catalogue
(`features/tracks.parquet`), joined by `build_features`, so a fresh checkout needs
no extraction and no AB cache for it. `prepare` reads it from the catalogue and
only falls back to `SPICA_AB_VECTORS` (default
`data/data/ab/lowlevel_vectors.parquet`) for catalogues built before that join.
The full 240-column file is a build input and is not published.
writes `pool/vectors.f32.npy` plus per-split `ctx/pos_vectors`, and standardises
with statistics from **training rows only**. The selected groups are
`VECTOR_PREFIXES` in `prepare.py`; the current set is the timbre envelope
(mfcc, gfcc, barkbands, erbbands, melbands means, 133 dims). With `--use-vectors`
the encoder gains a `vectors_net` block and the code raises if a vector model is
ever scored without its block, rather than silently substituting zeros.

Architecture hyperparameters live in one frozen `ModelConfig`
(`train/config.py`); the CLI overrides them, and its defaults are read from it.

> **Production features are always locally extracted.** The AB cache is training
> data only. A deployed model must be served from one uniform local analysis pass
> over the library's own audio — never from previously stored AB submissions —
> because AB describes a different file and mixing sources is measurably worse.

## Evaluation

Ranking against a handful of hand-built negatives is dominated by a
candidate-only prior — a "typical" track beats a deliberately odd one by default,
and a model can win without consulting the context. Everything is measured
instead against **pooled candidates**: 256 positives drawn from other rows of the
same source, plus the true one.

```sh
python -m train.ranker.run_baselines --keys 256     # chance, popularity, AB cosine
```

Test split, 257 candidates, chance 0.0039 — full leaderboard in `RESULTS.md`:

| | R@1 |
|---|---:|
| popularity | .0041 |
| AB cosine to the context mean | .0075 |
| model, best configuration (d=256, transformer, batch 512) | **.0415** |
| model, no context transformer | .0342 |

So the model is ~5.5× AB cosine on this candidate set. Context length is worth
reading carefully: `ctx_len` correlates with source (KEXP's contexts break at
missing features, The Current's run long), so comparisons across those buckets
confound source with context.

A null test confirms the metric behaves: with the pooled context zeroed the model
scores 0.0042 against 0.0039 chance, while the full model scores 0.0253 in the
earlier build.

### Three rank metrics, not one

They answer different questions and are not interchangeable; always compare two
checkpoints on the same script, device and prepared data.

| tool | question | candidate set |
|---|---|---|
| `eval.pooled_evaluate` (training) | can the model order 256 plausible next-tracks | 256 other rows' positives from the same source |
| `succ_eval` | is the top pick one of the anchor's recorded successors | whole catalogue, minus tracks by already-heard artists |
| `rank_library` | where does the positive land in the catalogue | whole catalogue, minus same recording, on-air tracks and heard artists |

All three use the same conventions: ties count **for** the model (rank counts
candidates *strictly above*), `hit@k` is `rank < k`, and the catalogue is
de-duplicated by recording MBID, not by `<source>:<mbid>` row. `hit@1` at
catalogue scale is near-tie sensitive — the 377 model moved .0425 → .0325 between
CPU and CUDA on identical data — so prefer `hit@10/32/100` and the median rank for
comparisons.

`flow_eval` is different again: it scores the recorded play ledger of the live
station (`$SPICA_STATE`) on the tagger attributes, for judging production
behaviour rather than model quality.

### Library scale

Pooled candidates answer "can the model order 256 plausible next tracks". Spica does
not preselect any more, so the deployed question is different: among the whole
catalogue, where does the positive land, and how large a library can the model serve?

```sh
python -m train.ranker.rank_library --run <run> --rows 2000
```

`hit@k` is the retriever question — can the positive be found at all. `r@1 at K` is
what a library of `K` tracks would score, derived from the measured full-catalogue
rank: the positive wins unless one of the `rank-1` tracks above it is drawn among the
`K-1` decoys. Recordings that appear under several sources are ties, not rivals.

`prep_v9`, val, 2,000 rows, 403,219 recordings (the `v9` release):

| | |
|---|---:|
| R@1 given 32 candidates | .350 |
| R@1 given 256 candidates | .148 |
| R@1 over the whole catalogue | .0000 (0 of 2,000) |
| median rank of the positive | 25,110 |
| positive in top 10 / 100 / 1k / 10k | 1.2% / 3.4% / 13.7% / 37.0% |

The model orders a shortlist well and retrieves badly. Part of that is the task —
at library scale the next track is not uniquely determined — and part is the training
regime: 512 in-batch negatives, never anything like 400k.

## The Current: in the dataset, poor generalisation, best excluded

**The Current is part of the published dataset** — 799k of 1.06M training rows
(76%), and 113k of 150k test rows. Its test positives overlap training at 99.4%
only because the station rotates 28k distinct tracks with 270 artists covering
half its plays. That is rotation, not leakage.

It still measures poorly as a training source. Pooled evaluation, test:

| trained on | KEXP | Deezer | The Current |
|---|---:|---:|---:|
| KEXP + Deezer | **.0707** | **.0529** | .0137 |
| all three | .0550 | .0309 | **.0489** |

Including it buys its own rows — the ones it can re-identify — and costs 22% on
KEXP, 42% on Deezer and 18% on unseen tracks. A model trained on The Current
alone also transfers badly: .168 on Deezer against .326 for a KEXP-trained model.
The diverse source teaches something portable; the rotation teaches scheduling.

**Recommendation: exclude The Current from training (`--sources kexp deezer`)
and keep it as an out-of-domain evaluation set.** If AAA-radio-style sequencing
is the target, include it — but do not read its own metrics as generalisation.

## Serving two round types

Spica offers candidates in directions (`continue`, `single_axis`, `contrast`,
`closing`, `familiar`), built from EffNet + DSP. Its `continue` group gates on
energy (±0.2), tempo (±20 bpm) and Camelot key (±2).

Reconstructed from AB lowlevel on KEXP rows: **87.1% of actual transitions fail
that gate** — real programming moves far more than it continues. Of the moves,
62% change tempo by >20 bpm, 44% change energy by >0.2, 18% differ only in key.

Consequences measured on KEXP test rows (k=6, chance .167):

| group | AB cosine | model |
|---|---:|---:|
| continue-shaped (candidates that pass the gate) | .226 | **.517** |
| move-shaped (candidates that fail it) | .169 (chance) | **.471** |

Cosine has no signal on moves at all — a deliberate turn is neither the closest
nor the furthest track — so ranking a switch group is where the ranker adds most.
The gate reconstruction is approximate (energy is normalised loudness here, not
Spica's classifier energy), so treat the 87% as indicative.

## Feature contract and drift

The 71 dims are AcousticBrainz high-level classifier probabilities
(`highlevel.<classifier>.all.<class>`), produced by Essentia plus Gaia's SVM chain.

Reproducing them locally is solved: Lempi's `tools/` (Vipunen, AGPL, Essentia)
runs AcousticBrainz's own static extractor and reimplements the Gaia transform
chain against AB's published models — all 18 classifiers within **max error
0.0072**. The remaining difference is audio encoding, and AB does not agree with
itself there: r ≈ 0.82 across multi-submission recordings, per-classifier MAE
0.038–0.107.

So: compute features **uniformly locally** for a library (mixing AB-sourced and
local vectors costs ~8 points of retrieval, all-local ~1), and train with jitter
matched to that MAE, since the model is trained on AB vectors and infers on local
ones. 27 s/track means recomputing the 452k training tracks is infeasible
(~3,400 CPU-hours).

`train.export` writes `ranker.ts.pt` (TorchScript, parity-checked), `vocab.json`
(feature names in order, artist and genre vocabularies, year normalisation,
schema version) and `artifact.json` (shapes). Artist names normalise as
`lowercase → [^a-z0-9]+ to space → strip`, anything absent becomes id 0.

## Known limitations

- Pooled candidates are sampled with replacement, so a popular positive can be
  duplicated among them; ties count against the model.
- ~3.5% of test rows share their exact `(prev, next)` transition with another
  split (repeated airplay). Sequence-level splitting cannot prevent that.
- The transformer contributes ~13% over a mean-context model in one measurement
  taken on the previous build; it has not been re-measured on `v2`.
- Only ~222k MBIDs have AB vectors; anything else needs local extraction.
- Genre is capped at the 512 most-played genres; a track's remaining tags are
  recorded only as an "other" flag.
