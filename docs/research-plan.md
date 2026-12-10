# Spica ranker — execution plan (handoff-ready)

Working document. Do not commit unless requested.

**How to use this doc (executing agent).** Follow the workstreams in order. Every step
has exact commands and an **acceptance gate** — do not proceed past a failed gate; report
it. **Decision flags** have pinned defaults: use them, do not improvise. Ask the user
only where a step is explicitly marked `[USER]`. Read §0.5 (canonical data & environment)
before touching anything — the local tree is stale and will silently corrupt results if
used as canonical.

Companion docs: `train/ranker/RESULTS.md`, `train/ranker/README.md`, `DATASETS.md`,
`HANDOFF.md`. Production code: `~/code/spica`. Live state: `/srv/spica/state`.

---

## 0. Diagnosis (why this plan)

**Production (`/srv/spica/config/stations.json`, `spica/picker/rank.py`).** `all` ranks the
whole library (~4,762 candidates), subtracts heuristic penalties, takes a diverse top-16,
samples at temp 0.5. `alt` is a tight alt/indie corridor (~1,145). Direction groups are
deprecated. Active penalties: `year`, `artist`, `transition`.

**The transition guard is a 2-axis heuristic** (`penalties.py`):
`8.0 × max(0, max(|Δenergy|,|Δvalence|) − 0.15)`, from the on-air track at pick time, on
tagger-predicted attributes.

**Ledger analysis (`/srv/spica/state/history`, matched by pick id+time, classified by
`reason`, tags from `analysis.db`).** Audible jump from preceding track:

| station | source | n | max(ΔE,ΔV) mean | p90 | frac >0.3 | frac >0.4 |
|---|---|---|---|---|---|---|
| alt | ranker | 610 | 0.133 | 0.213 | 1.3% | 0.0% |
| alt | llm (deepseek-v4.1-flash) | 974 | 0.251 | 0.458 | 34% | 15.9% |
| all | ranker | 101 | 0.123 | 0.187 | 0.0% | 0.0% |
| all | llm | 30 | 0.185 | 0.352 | 23% | 3.3% |

- Guard overrides the ranker's raw favourite in **54% (alt) / 57% (all)** of picks.
- Every worst ledger jump is an **LLM set-mode pick**, not a ranker pick.
- Residual ranker "wrong mood" on `all` is **texture/genre/acousticness at flat E/V**
  (Tool→Bloc Party ΔE 0.00; NIN→Los Natas ΔAc 0.47; Solaris→Everything Everything ΔAc 0.49).
  The E/V guard is blind to these.

**R@1 plateau (`RESULTS.md`).** Only data (v9 +9.6%, z=12) and inductive bias (transformer
+17%, year −33%, lowlevel −25%) moved it. Architecture/features/negatives: noise.
Successor `hit@1` ≈ cosine. Identification is orthogonal to the product goal.

**Goal.** Internalize multi-axis coherence into the ranker so the heuristic guard can be
relaxed and deliberate moves become possible; recover the ~90% of transitions discarded by
the feature gate; **measure flow, not R@1**.

---

## 0.5 Canonical data & environment — READ FIRST

**The local server tree is STALE and pre-NTS. Do not use it as the training corpus.**
Verified states (none agree):

| artifact | recordings | sources | lowlevel | verdict |
|---|---|---|---|---|
| `work/prep/meta.json` | 234,412 | 7 (no NTS) | 442 | STALE — do not use |
| `data/data/output/features/tracks.parquet` | 259,936 | — | 527 | STALE — do not use |
| `data/data/output/transitions.parquet` | 6,038,589 edges / 851,170 nodes | 7 (no NTS) | — | usable for teacher, NTS gap |
| `data/data/ab/lowlevel_numeric.parquet` | 377,147 mbids | — | 527 | covers 86.4% of v9 catalog |
| **HF `rxavier/spica-transitions` (canonical)** | **403,219 rows / 315,394 mbids** | **8 (incl NTS)** | **527→377** | **USE THIS** |
| released HF `spica-ranker` | — | — | 377 + year, no artist/genre/hl | student architecture target |

**Canonical student corpus = HF v9**, verified at revision `cc3b137`:
`features/tracks.parquet` 403,219 rows (527 `ll_` + 71 `hl_` + 8 meta);
`context/train` 599,485 / `val` 169,670 / `test` 84,043. Catalogue is source-keyed
(`<source>:<mbid>`); 315,394 distinct mbids. `prepare` narrows 527→377 (drops 150:
85 undefined, 35 constant, 3 provenance, 9 degenerate, 18 duplicate — see
`train/ranker/lowlevel_dropped.csv`).

**The full transition graph is NOT on HF.** HF publishes only context rows + catalogue
scalars. The raw graph exists locally (6.04M, 7 sources, no NTS). The **NTS plays do
exist locally** (`data/data/nts/`: full store + `plays.parquet`, 1,497,395 plays) even
though `data/data/source/` is empty (KEXP/Deezer/BBC/WXYC tables were deleted after the
2026 build). NTS edges are recovered from those plays by
`data/transitions/build/nts_edges.py` (ISRC→MB→artist/title resolution, same order as
`resolve_mbids`, DuckDB capped at 6 GB spilling to `/media`) →
`data/data/nts/nts_edges.parquet`.

**AB vectors (key/HPCP/MFCC) are NOT on HF** — only in the AB cache. Sources checked:
- Local cache `data/data/ab/lowlevel_cache.sqlite` (486,011 payloads): 86.4% of v9.
- `/media/spica-cache/ab/lowlevel_cache.sqlite` (28 G, on the media volume): all
  non-NTS sources ~99–100%; **NTS 40%** (its 35.2% shared-with-another-source mbids are all
  present; NTS-exclusive are ~16% present). AB dump CSVs in
  `/media/spica-cache/spica-transition-dumps/ab-lowlevel-features` (tonal/rhythm/lowlevel,
  with `key_key`/`key_scale`) cover only ~35% of the still-missing NTS-exclusive ones.
- Net: **~half of NTS-exclusive recordings are absent from every local AB source**;
  fill by re-fetching from the AB API (batched, `ab_lowlevel_extra.py`).
- The v9 catalogue itself has **0% null lowlevel scalars for every source incl NTS** (its
  scalars were built from a fuller cache), so only vector recovery is affected.
- `/media/spica-cache/spica/tables/lowlevel_extra.parquet` (108,479 rows × 378) is the
  cached-but-unflattened numeric set to merge (§Workstream B step 1).

**Desktop is ONLINE as needed** (`wakeonlan d8:5e:d3:4c:17:2c` from the server; verify
`ssh rafael@desktop`). It holds the RTX 3090 but **not** the repo or data — the data box is
the server's `/media` volume. Heavy training must run on the desktop
(`HANDOFF.md`: no heavy training on the 14 GB server). No passwordless sudo on desktop.

**Machine routing.**
- Server (14 GB): HF download, `prepare`/`splits` (peak ~1 GB row-group), teacher graph
  build + PMI/SVD (sparse), ledger replay, flow-eval harness, feature audit. No training.
- Desktop (RTX 3090): all model training (baseline repro, distillation, ablations).
  `[USER]` must wake it (WoL MAC `d8:5e:d3:4c:17:2c`) and confirm `ssh rafael@desktop`.
  No passwordless sudo on desktop — ask the user for any sudo there.

**Env vars (set in every shell).**
```sh
export SPICA_WORK=$HOME/code/spica-transitions/work
export SPICA_RAW=$SPICA_WORK/data      # HF download lands here
export SPICA_PREP=$SPICA_WORK/prep
export SPICA_RUNS=$SPICA_WORK/runs
```
Run modules from the repo root: `uv run --project train python -m train.ranker.…`
(data pipeline: `uv run --project data python -m data.…`).

---

## Workstream 0 — data reconciliation & setup (do first; gates everything)

**Goal.** A verified v9 student corpus (377-dim) and a teacher graph covering the catalogue.

**Steps.**
1. Download canonical HF v9 (server):
   ```sh
   uv run --project train python - <<'PY'
   from huggingface_hub import snapshot_download
   import os
   snapshot_download("rxavier/spica-transitions", repo_type="dataset",
                     local_dir=os.environ["SPICA_RAW"])
   PY
   ```
   Layout after download: `$SPICA_RAW/context/{train,val,test}.parquet`,
   `$SPICA_RAW/features/tracks.parquet`.
2. Prepare + splits (server):
   ```sh
   uv run --project train python -m train.ranker.data.prepare \
       --data-dir "$SPICA_RAW" --prep-dir "$SPICA_PREP"
   uv run --project train python -m train.ranker.data.splits --prep "$SPICA_PREP"
   ```
3. **Acceptance gate G0** (assert all):
   - `$SPICA_PREP/meta.json`: `pool.rows == 403219`; `pool.sources` has 8 entries incl
     `nts`; `len(lowlevel.columns) == 377`.
   - splits: train 599,485 / val 169,670 / test 84,043.
   - If any fails: STOP, report. Do not train on a mismatched corpus.
4. Build the teacher graph (server) — **union of three edge sources**, mbid→mbid:
   - **Local full graph** (recovers feature-less transitions): read
     `data/data/output/transitions.parquet` (`prev_id`,`next_id`), join to
     `data/data/output/tracks_resolved.parquet` (`id`→`mbid`), drop null mbids.
     → ~6.04M edges, 851,170 nodes, 7 sources.
   - **NTS edges from plays** (`data/transitions/build/nts_edges.py`, run once):
     `data/data/nts/plays.parquet` → resolved mbid sequences → consecutive edges →
     `data/data/nts/nts_edges.parquet`. Gives NTS its full play volume instead of the
     HF context subset.
   - **HF context-derived edges** (fallback / cross-check): read
     `$SPICA_RAW/context/{train,val,test}.parquet` (`ctx_ids`,`pos_id`,`ctx_len`); ids are
     `<source>:<mbid>`; for each row emit edges `ctx_ids[j]→pos_id` for `j < ctx_len`,
     stripping the `<source>:` prefix to mbid.
   - Union, dedupe. Node index = sorted distinct mbids.
   - **Acceptance gate G0b**: graph covers ≥99% of the 315,394 catalogue mbids; node set
     includes NTS mbids; report edge/node counts. (Local-only graph covers 86.4% — fails;
     the HF union is required.) Measured HF-context edges by source (Σ ctx_len, before
     dedupe): kexp 1,025,788 · wxyc 144,644 · nts 106,469 · abc 97,908 · bbc6 85,247 ·
     bbc1 57,211 · deezer 44,171 · bbc2 34,139. All 76,474 NTS catalogue mbids appear in
     context rows. NTS is structurally under-represented (~1.7% of union edges vs ~18% of
     original plays) because its plays were deleted locally: **normalize edge weights per
     source before PPMI** (pinned default) so NTS is not drowned by KEXP/WXYC volume.
   - Output: `$SPICA_WORK/teacher/edges.parquet` (mbid_a, mbid_b),
     `$SPICA_WORK/teacher/nodes.json` (mbid→row).
   - `[USER]` upgrade option: if the desktop is woken, rsync its full v9
     `output/transitions.parquet` (7.45M, 8 sources) and use it directly instead of the
     union. Verify 8 sources before substituting.

**Output.** Verified `$SPICA_PREP` (377-dim v9) + teacher edge list. Everything downstream
uses these, never the stale local prep/output.

---

## Workstream A — flow-eval harness (gates all model work)

**Goal.** The product metric, replacing R@1 selection.

**Inputs.** `/srv/spica/state/{index.db,analysis.db,history/*.jsonl}`; station rules from
`/srv/spica/config/stations.json`; `$SPICA_PREP` catalogue; a model checkpoint.

**Spec (`train/ranker/flow_eval.py`, new).**
- Snapshot the `all` and `alt` libraries: candidate rows = station rules minus live guards,
  exactly as `spica/picker/rank.py:candidates` computes them. Reuse `analysis.db:track_tags`
  (9 attributes) and `track_embeddings`.
- Replay N contexts (default 2,000) drawn from real history (`history/<station>.jsonl`),
  oldest-first up to 6 picks, stopping at the most recent rotation (mirror `rank._context`).
- Score candidates with the model; optionally apply the production penalties
  (`penalties.penalty_for_rows` + `transition_penalty`); take diverse top-16; sample temp 0.5.
- **Metrics per picked transition** (vs the audible predecessor): Δenergy, Δvalence,
  Δacousticness, Δdanceability, Δtempo, Δloudness — mean/p90/frac>threshold. Combined
  "wrong mood" rate. Genre/era movement; distinct artists/genres/eras in top-k (diversity);
  guard-override rate (`ceiling − chosen_raw`).
- **Pinned thresholds**: sharp E/V jump = `max(ΔE,ΔV) > 0.4`; texture jump = `ΔAc > 0.4`.
- **Identification regression guard**: pooled R@1 (256 cand) + successor `hit@k` must not
  collapse vs the v9-nohl baseline. Add **work-level dedup** (join MB `l_recording_work`;
  a different recording of the same work counts as a hit).
- **Listening protocol**: export worst-20 + random-20 transitions per model for blind A/B.
  `[USER]` rates them. LLM judge only if calibrated against the user's ratings first
  (the DeepSeek DJ made 16% sharp jumps — not a trusted mood judge).

**Acceptance gate GA.** Harness reproduces the ledger baseline: `all` ranker frac>0.3 ≈ 0,
`alt` ≈ 1.3%; guard-override ≈ 57%/54%. If it doesn't match, the harness is wrong — fix
before using it to judge models.

**Output.** `flow_eval.py` + baseline JSON for current ranker+guard on `all` and `alt`.

---

## Workstream B — recover the discarded AB low-level vectors

**These are LOW-LEVEL signal descriptors, not the deprecated high-level classifiers.**
`tonal.*`/`lowlevel.*`/`rhythm.*` are raw Essentia measurements (KeyExtractor, HPCP, MFCC).
They were dropped only because `ab_lowlevel_numeric` materializes numeric *scalars*, so
vectors and strings fall out. The 71 high-level (`hl_genre_*`, `hl_mood_*`, `hl_timbre_*`)
are MTG-deprecated SVM probabilities, confirmed noise — **stay dropped, do not re-ablate**.

**Fields to recover (confirmed in the cache payload):**

| field | shape | meaning | priority |
|---|---|---|---|
| `tonal.key_key`, `tonal.key_scale` | str | key identity (absent today) | high |
| `tonal.chords_key`, `tonal.chords_scale` | str | chord-based key | high |
| `tonal.hpcp.mean` (+8 stats) | 36 | pitch-class profile | high |
| `tonal.thpcp` | 36 | key-invariant harmonic profile | high |
| `tonal.chords_histogram` | 24 | chord distribution | high |
| `lowlevel.mfcc.mean` | 13 | timbre | high |
| `lowlevel.gfcc.mean` | 13 | timbre | medium |
| `lowlevel.barkbands.mean` | 27 | spectral profile | medium |
| `lowlevel.erbbands.mean`, `melbands.mean` | 40 | spectral profile | medium |
| `lowlevel.spectral_contrast_coeffs/valleys.mean` | 6 | texture | medium |

**Steps.**
1. **Coverage gate GB0**: report fraction of the 315,394 catalogue mbids present in
   `data/data/ab/lowlevel_cache.sqlite`. Expect ≥86.4% (local numeric coverage). The
   ~42,754 NTS-heavy gap is NOT in the local cache.
   - `[USER]` decision for the gap: (a) wake desktop + rsync its complete AB cache
     (preferred), or (b) re-fetch AB payloads for the missing mbids
     (`data/common/ab/ab_lowlevel_extra.py`), or (c) proceed with 86.4% coverage and treat
     the rest as vector-OOV (zero block + missing flag). **Default: (c) for v0**, upgrade
     to (a) when the desktop is available.
2. Re-flatten the cache to a vector/categorical parquet keyed by mbid (extend
   `data/common/ab/flatten_lowlevel.py`; keep the 527 scalars byte-compatible). Extract the
   high-priority fields first.
3. **Audit**: per field, % defined across the catalogue, value distribution. Key strings
   especially (how many tracks have a confident key vs the 100%-undefined `key_*_strength`
   scalars). Output a feature-audit table.
4. **Drift check GB1 (done, Dec 2026)**: 48 library tracks with AB vectors compared against
   local Essentia extraction (the AB extractor binary, music 1.0). HPCP/THPCP agree well
   (HPCP mean .950 median .999 min .682; rotation-invariant .969; THPCP .963 min .820);
   the **key label agrees on only 35/48 (73%)**, 37/48 same tonic. Conclusion: key
   estimators are unstable; **use HPCP/THPCP, drop the key string** (see decision flags).
5. **Encoding (pinned defaults)**: key = one-hot(`key_key`, 24) + one-hot(`key_scale`, 2);
   HPCP/THPCP = L2-normalized 36-dim; chords_histogram = L2-normalized 24; MFCC/GFCC mean =
   standardized 13. Add as new encoder blocks alongside the 377; keep catalogue-encodable-
   once + numpy-runner contract. Missing vector → zero block + a missing flag.
6. **Ablate on the flow metric (A)**, not R@1. Add blocks in priority order. Keep pooled
   R@1 as a regression guard.

**Output.** Vector parquet + audit table + extended `prepare` + ablation results on flow.

---

## Workstream C — full-corpus teacher → content-student distillation

**STATUS (Dec 2026): FAILED at gate GC1.** Stage-1 embedding regression plateaus at
held-out cosine **0.340** (gate 0.4, 100 epochs, 269,642 targets). Recorded in
`RESULTS.md` under negative results. Do not proceed to stage 2 until Workstream B adds
content features or the teacher is improved; re-run GC1 then.

**Goal.** Inject the ~90% discarded transitions' coherence structure into the content model.

**Teacher (ID-based, server, no GPU).**
- Input: Workstream 0 edge list (union graph).
- **Pinned v0 recipe**: symmetric co-occurrence counts → **PPMI** (positive PMI) →
  **`sklearn.decomposition.TruncatedSVD(n_components=256, n_iter=7, random_state=0)`** on
  the sparse CSR matrix. Output `teacher_emb.npy` [n_nodes, 256] + `nodes.json`.
  Memory: ~894k nodes sparse + a few 894k×256 dense (~1 GB each) — fits 14 GB. If SVD is
  too slow, reduce to d=128 (flag, do not silently change).
- Node granularity: mbid. Keep all nodes with ≥1 edge; rare-node noise averages out
  (student distills only catalogue nodes).
- v1 (optional, desktop): item2vec or small SASRec for trajectory. Only after v0 is judged.

**Student (= released architecture, desktop 3090).**
- Config: `d_model 256`, 2-layer context transformer + cross-attention, **377 lowlevel +
  year, `--no-artist --no-genre`**, no high-level (current encoder already excludes it).
  This matches v9-nohl / the released `spica-ranker`.
- **Stage 1 — embedding regression**: for each catalogue mbid with a teacher embedding,
  regress the student encoder output (L2-normalized) onto the teacher embedding
  (L2-normalized), cosine/MSE loss. lr 3e-4, ~10 epochs over the catalogue.
  **Gate GC1**: report mean cosine(student, teacher) on a held-out catalogue slice;
  expect >0.4. If ~0, acoustics don't predict the teacher structure — stop and report
  (this is itself a finding: the residual is semantic, not acoustic).
- **Stage 2 — score distillation + ranking**: teacher score for (ctx, cand) =
  `mean_{j<ctx_len} dot(teacher_emb[ctx_j], teacher_emb[cand])`. Student loss =
  `α·KL(softmax(teacher_scores) ‖ softmax(student_scores)) + (1−α)·CE(in-batch)`,
  **α=0.5 default**, over the existing in-batch candidates with the standard false-negative
  guards. Then fine-tune α→0 (pure ranking) if flow improves.
- **Acceptance gate GC2 (on A, `all` library)**: student **without** the E/V guard has
  multi-axis sharp-jump rate ≤ current ranker+guard; texture/genre coherence improves;
  deliberate moves appear (era/genre movement up vs the over-smoothed corridor); pooled
  R@1 / successor hit@k do not collapse.

**Inference unchanged.** Student stays content-only; catalogue encoded once; numpy runner
works; cold-start works. Teacher discarded after training. (Do NOT feed the teacher
embedding as an inference input — that leaks ID and breaks cold-start.)

**Output.** Teacher artifacts + distillation training script + ablation grid
(teacher type × α × guard on/off), judged on A.

---

## Workstream D — objective realignment (composes with C; gated by A/C)

- **Multi-positive soft labels**: for anchors with multiple observed successors (median 12),
  spread target mass over the successor set instead of one-hot. Pinned: empirical
  distribution over the successor set, smoothed (add-ε), popularity-corrected.
- **Coherence-margin variant**: pointwise quality with *multi-axis* synthetic incoherent
  negatives (texture/genre/harmonic). **Not same-artist negatives** (−30% different-artist
  R@1, proven).
- **No direction tokens** (deprecated in production).
- Select checkpoints on the flow metric, never R@1.

---

## Workstream E — production guard fixes (cheap, independent, can ship first)

Spica-side (`~/code/spica`), validated by ledger replay against A. Buys time while C/D run.

- **Anchor blindness**: guard is computed at pick time, but rotation/standby/queue shifts
  the audible predecessor (worst alt ranker jump 0.40 had a `fallback_rotation` prev).
  Re-score at air time, or penalize against the queued predecessor.
- **Extend guard axes**: add acousticness/texture (ΔAc up to 0.49 in ledger); optionally
  tempo/danceability. Tune weight/deadband by ledger replay. All 9 attributes are already
  predicted; only E/V used.
- **Valence noise**: valence R² .746 (weakest strong axis). Quantify guard errors from tag
  noise; consider calibration/down-weighting.
- **Over-smoothing**: guard overrides raw favourite 57% on `all`. `[USER]` listening test
  (A) decides how far to relax once C internalizes coherence. Do not relax before GC2 passes.

---

## Decision flags (pinned defaults — do not improvise)

| decision | default | upgrade / flag |
|---|---|---|
| student corpus | HF v9 (403,219 / 377 / 8 src) | never local stale prep |
| teacher graph | union local 6.04M + HF-context edges | desktop full v9 graph if woken `[USER]` |
| teacher model | PPMI + TruncatedSVD d=256 | item2vec/SASRec v1 after v0 judged |
| distillation | embed-regress → α=0.5 KL+CE → α→0 | tune α on flow metric |
| key encoding | HPCP/THPCP (L2); key string dropped | drift check: key label disagrees 3/7 vs local extraction, HPCP cos .82–1.00 |
| NTS vector gap | fetch missing NTS payloads from the AB API (batched, retry) | or rsync the fuller cache `[USER]` |
| guard relaxation | keep guard until GC2 passes | relax only after C succeeds |
| training machine | desktop 3090 | `[USER]` wake desktop; no heavy training on server |
| re-materialize 109k cached scalars | NOT on critical path | optional v10 catalogue expansion (breaks v9 comparability) |

---

## What NOT to do (evidence-backed)

- More width/depth/heads — neutral across the leaderboard.
- Same-artist negatives — −30% different-artist R@1.
- Cosine preselection — recalls true next track 0.30%.
- Online text tower / TinyBERT — literal title matching; heavy model can't run on simple
  hardware. Offline LLM encoding only if A shows the residual is genuinely semantic.
- **LLM-as-mood-teacher** — DeepSeek DJ made sharp jumps on 16% of picks; worse than ranker.
- **Re-ablating the 71 high-level classifiers** — MTG-deprecated + confirmed noise.
- R@1-driven checkpoint selection — orthogonal to the product goal.
- Re-gating highlevel→lowlevel — only 1,613 MBIDs gain.
- **Using local `work/prep` or `output/features` as canonical** — stale/pre-NTS (see §0.5).
- Classifying the ledger by date — LLM set-mode picks ran interleaved past 2026-11-24;
  classify by pick `reason`.

---

## Appendix — verified numbers & references

**Canonical HF v9 (revision cc3b137, verified).**
- `features/tracks.parquet`: 403,219 rows, 606 cols (527 `ll_` + 71 `hl_` + 8 meta),
  315,394 distinct mbids (source-keyed catalogue).
- `context/`: train 599,485 / val 169,670 / test 84,043 (= 853,198).
- Context rows by source: kexp 445,561 · wxyc 107,136 · abc 71,288 · nts 71,329 ·
  bbc6 66,637 · bbc1 46,741 · bbc2 29,015 · deezer 15,491.
- Context id format: `<source>:<mbid>`; `ctx_ids` list ≤6, `pos_id`, `ctx_len`.

**Local stale state (verified — do not use as canonical).**
- `work/prep`: pool 234,412, 7 sources (no nts), 442 lowlevel.
- `output/features/tracks.parquet`: 259,936 rows, 527 ll + 71 hl.
- `output/transitions.parquet`: 6,038,589 edges, 7 sources (no nts), 851,170 resolved nodes.
- `tracks_resolved.parquet`: 3,061,118 rows, 7 sources (no nts).
- `lowlevel_numeric.parquet`: 377,147 mbids; covers 272,640 / 315,394 (86.4%) of v9 catalogue.
- `lowlevel_cache.sqlite`: 486,011 payloads (108,864 more than materialized numeric).
- Local graph covers 272,580 / 315,394 (86.4%) of v9 catalogue; gap is NTS (44% covered),
  all other sources 99–100%.

**AB payload vectors (confirmed present in cache, dropped by scalar flattener).**
`tonal.key_key`/`key_scale`/`chords_key`/`chords_scale` (str), `tonal.hpcp.mean`+8 stats (36),
`tonal.thpcp` (36), `tonal.chords_histogram` (24), `lowlevel.mfcc.mean/cov/icov` (13),
`gfcc.*` (13), `barkbands.*` (27×9), `erbbands/melbands.*` (40×9),
`spectral_contrast_coeffs/valleys.*` (6×9), `rhythm.beats_loudness_band_ratio.*` (6×9),
`rhythm.beats_position` (variable).

**Files.**
- Student corpus: HF `rxavier/spica-transitions` → `$SPICA_RAW`.
- prepare/splits: `train/ranker/data/{prepare,splits}.py` (prepare narrows 527→377).
- Teacher graph inputs: `data/data/output/{transitions,tracks_resolved}.parquet` +
  `$SPICA_RAW/context/*.parquet`.
- AB cache/flattener: `data/data/ab/lowlevel_cache.sqlite`,
  `data/common/ab/{flatten_lowlevel,ab_lowlevel_numeric,ab_lowlevel_extra}.py`.
- Model/encoder: `train/ranker/models/{ranker,encoder}.py` (encoder has NO high-level block),
  `train/ranker/config.py`. Trainer/eval: `train/ranker/{train,eval,succ_eval,rank_library}.py`.
- Dropped scalars: `train/ranker/lowlevel_dropped.csv` (150 rows).
- Production: `~/code/spica/spica/picker/{rank,penalties}.py`,
  `/srv/spica/config/stations.json`, `/srv/spica/state/{analysis.db,index.db,history/}`.
- Desktop: `ssh rafael@desktop` (GPU box; wake with `wakeonlan d8:5e:d3:4c:17:2c`),
  RTX 3090. No repo/data there; no passwordless sudo.
- Data box: `/media` (`media-vg/media`): `/media/spica-cache/{ab,mb,spica,tables,spica-transition-dumps}`.

**Reproduce the ledger analysis.** Match each aired pick in `history/<station>.jsonl` to its
pick entry in `history/<station>.picks.jsonl` by id and latest pick time ≤ air time;
classify by `reason` (`Ranker`/`Random`/else LLM). Join `analysis.db:track_tags` for the
audible predecessor and the pick; compute per-axis deltas. Do NOT classify by date.