# spica-transitions

Build a transition dataset from **KEXP plays (2020-2022)** joined to
**AcousticBrainz** features. Intended to validate the idea of a small transition
ranker / reranker for [Spica](https://github.com/rxavier/spica) before scaling to
more sources.

Scope is deliberate:

- **2020-2021 train, 2022 test.** KEXP only starts populating recording MBIDs in
  2020; AcousticBrainz froze in mid-2022, so 2022 is both a temporal holdout and a
  measure of the recency gap.
- **No audio.** Features come from AcousticBrainz MBIDs. The mood/timbre heads in
  `features.parquet` are the low-level CSV fields (bpm, key, danceability, onset
  rate, loudness, dynamic complexity). The 10 mood/timbre heads can be fetched
  later from `/api/v1/high-level` for the same MBIDs.
- **KEXP data is for private research.** KEXP's Terms of Use restrict copying;
  check before redistributing this dataset or weights trained on it.

## Pipeline

```
KEXP /v2/plays  ──►  data/kexp.sqlite (raw_pages + plays)
                          │
AcousticBrainz CSVs ──►  data/ab/features.parquet (only used MBIDs)
                          │
                          ▼
                  data/pairs.parquet  (anchor, candidate, label, features, text)
```

## Commands

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python httpx polars tqdm zstandard

# 1. fetch plays (resumable, ~4.5k API pages)
.venv/bin/python -m spica_transitions fetch-kexp

# 2. download the three AB feature dumps (~3.3 GB)
.venv/bin/python -m spica_transitions fetch-ab

# 3. filter AB to the MBIDs actually used
.venv/bin/python -m spica_transitions build-ab

# 4. fetch the AB mood/timbre/voice heads (resumable, ~2.6k batches)
.venv/bin/python -m spica_transitions fetch-highlevel --concurrency 20

# 5. build positive/negative transition pairs
.venv/bin/python -m spica_transitions build-pairs --negatives 4

# 6. train and evaluate the LightGBM baseline
.venv/bin/python -m spica_transitions train

# counts
.venv/bin/python -m spica_transitions stats
```

## `pairs.parquet`

One row per (anchor, candidate) pair. `label=1` is the track that actually
followed the anchor in a KEXP show segment.

| column | meaning |
|---|---|
| `anchor_id`, `candidate_id` | MusicBrainz recording MBIDs |
| `label` | 1 = actual next track, 0 = negative |
| `negative_type` | `next`, `same_show_lag2..N` (hard), `random` (easy) |
| `split` | `train` (2020-2021) or `test` (2022) |
| `show_id`, `a_dt`, `lag` | provenance |
| `a_*`, `b_*` | anchor / candidate features |
| `bpm_delta`, `bpm_logratio`, `bpm_abs` | tempo distance |
| `camelot_dist` | circular key distance (0-6) |
| `dance_delta`, `onset_delta`, `dyn_delta`, `loudness_delta` | timbral/energy proxies |
| `same_artist`, `same_album`, `year_delta` | |
| `anchor_text`, `candidate_text` | serialized for a cross-encoder reranker |

### Why both feature types

- **LightGBM / LambdaMART** can train directly on the numeric deltas. 10⁵-10⁶
  rows is plenty.
- **A pretrained reranker** (e.g. a BGE/MiniLM cross-encoder) can be LoRA-fine-tuned
  on `(anchor_text, candidate_text, label)`; the same rows support listwise or
  pairwise loss. The text is deliberately compact: artist, title, album, year,
  bpm, key.

## Notes and caveats

- `plays` keeps only music rows with an MBID; air breaks are dropped.
- **Default negatives are same-month, other-show, different-artist.** They are
  tracks the station played around the same time, so the model has to learn
  transition quality rather than "2020 vs 2026". Whole-window random negatives
  were removed after they made `year_delta` the dominant feature.
- `--hard-same-show` optionally adds later tracks from the same set. They are
  plausible transitions too, so they are a noisy hard contrast and off by
  default.
- `same_artist` / `same_album` are in the parquet but **not** model features:
  negatives are different-artist by construction and Spica excludes same-artist
  candidates at inference, so using them would be a shortcut.
- AB coverage is ~85% for 2020-2021 and lower for late 2022. Pairs where either
  side lacks `bpm`/`key` are dropped.
- This is a validation corpus from one station. It says nothing about generalising
  to Spica's library until the features and protocol are checked against held-out
  shows and, later, ListenBrainz playlists.

## First result (2026-11-25)

102,847 train positives / 48,252 test positives; 512k / 241k pair rows.
Same-month other-show negatives, 2020-2021 train, 2022 test.

| model | MRR | hit@1 | hit@5 | NDCG@5 |
|---|---:|---:|---:|---:|
| LightGBM, full | 0.419 | 24.8% | 64.8% | 0.454 |
| LightGBM, no mood/timbre heads | 0.406 | 23.4% | 64.0% | 0.442 |
| LightGBM, no year_delta | 0.383 | 20.9% | 62.3% | 0.419 |
| bpm distance | 0.315 | 13.8% | 57.6% | 0.353 |
| key distance | 0.295 | 11.8% | 55.9% | 0.334 |
| random | 0.287 | 11.1% | 55.1% | 0.325 |

Transitions are learnable from AB features, but the lift is driven mostly by era
(`year_delta`), onset/timbre and mood deltas; the ten heads add only ~+0.013 MRR
over the low-level features. That leaves room for a pretrained reranker's world
knowledge, and for a candidate pool that matches Spica's generator.

## Reranker candidates (measured)

Fine-tuned on the 3090, exported to int8 ONNX, evaluated on the CPU box
(Ryzen 5 PRO 2400G, 4 cores / 8 threads). One inference = rank ~32 candidates
for one set.

| model | params | int8 file | CPU / 32-cand set | RSS | test MRR | hit@1 | hit@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **TinyBERT-L2** | 4.4M | 4.3 MB | **44.7 ms** | ~16 MB | 0.420 | 25.6% | 64.3% |
| MiniLM-L6 | 22.7M | 22 MB | 633 ms | ~27 MB | 0.433 | 26.8% | 65.3% |
| LightGBM (numeric) | — | 3.4 MB | <1 ms | ~10 MB | 0.419 | 24.8% | 64.8% |
| bge-reranker-base | 278M | 279 MB | 4.4 s | ~300 MB | — | — | — |

- int8 quantization was effectively lossless (TinyBERT int8 full test matched
  PyTorch to 3 decimals).
- TinyBERT-L2 matches the numeric LightGBM while using text; MiniLM-L6 adds
  ~+1.5–2 pp MRR/hit@1 for ~14× the CPU.
- Both run per set, not per track, so the load is a short burst. At one set per
  20 s, TinyBERT is ~0.9% of one core and MiniLM ~12%; at realistic set
  intervals (~20 min) both are negligible.
- Default recommendation: **TinyBERT-L2 int8**. Quality option: **MiniLM-L6
  int8**. bge-base does not fit this CPU.

## Next steps

1. Integrate the int8 reranker behind the picker (lazy load, 2–4 ORT threads,
   LightGBM fallback).
2. Improve labels before scaling: LLM pairwise ratings and a candidate pool that
   matches Spica's generator, not just same-month radio rotation.
3. If TinyBERT quality plateaus, distil MiniLM-L6 into it on the 3090.
4. Add ListenBrainz playlists (CC0) for scale and a second taste distribution.
