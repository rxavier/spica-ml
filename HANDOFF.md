# Handoff — 2026-12-25, 46-source rebuild and clean_v3

The canonical build lives at `/media/spica-cache/work-data/output` on the server
and `/mnt/ssd-storage/spica-ml/data/data/output` on the desktop, and is published
to `rxavier/spica-transitions`.

- 46 sources: added WREK, Confessor (WPFW/WSLR), WUVT, Echoes, Hearts of Space,
  and expanded WFMU to the full 2000–2026 archive. Deezer/Jazz24 remain excluded.
- All 46 source play tables were re-resolved against the required release-aware
  `mb/derived/key_resolution.parquet`; pre-disambiguation plays are backed up at
  `/media/spica-cache/work-data/plays_backup_20261225`. AB numeric/vector parquets
  hold 1,075,987 MBIDs on the server.
- Dataset: assembled tracks 10,928,083 / transitions 31,763,368 / sequences
  3,346,088; catalogue **1,590,639 recordings / 690,174 MBIDs / 668 cols**
  (1,551,955 with a year); feature transitions/context **4,213,997** (train
  2,952,038 / val 842,779 / test 419,180); year null 1.88–1.89%.
- Training: `prep_46` (`ll527-vec133-v1`) and run `clean_v3` on the desktop,
  same recipe as `clean_v2` (d=256 transformer, vectors, soft successors 1.0,
  batch 512, lr 4e-4, 20 epochs). Full-val R@1 .07786 / NDCG@10 .16301; test R@1
  .07563 / NDCG@10 .15999 (vs `clean_v2` .07501 / .07257 R@1). Artifacts:
  `/mnt/ssd-storage/spica-ml/work/runs/clean_v3`; release staging:
  `/mnt/ssd-storage/spica-ml/work/release/spica-ranker-clean-v3`.
- Published HF: model `rxavier/spica-ranker` @ `5fb2f96a` (1,785,137 params;
  Torch/numpy parity 3.8e-6); dataset `rxavier/spica-transitions` @ `fb277fbe`
  (four Parquet files + card; remote LFS SHA-256 verified).
- Desktop sleep restored to 120 s after training/publishing. `prep_clean2` /
  `clean_v2` remain for comparison.

## 2026-12-23 rebuild, disambiguation, and clean_v2

The 2026-12-23 rebuild lives at `/mnt/ssd-storage/spica-ml/data/data/output`
(desktop) and is published to `rxavier/spica-transitions`.

- 40 sources: Deezer/Jazz24 excluded, NTS placeholders removed; SRF 1/3/Virus kept.
- Release-aware MBID disambiguation (`data.common.mb.disambiguate`) chooses
  ambiguous recordings by source-album hits, official-release count, earliest
  official year, MBID. Remix titles are never folded by stripped-title passes.
- 74,902 missing new MBIDs were checked against AB: 46,075 payloads fetched;
  AB parquets hold 955,762 MBIDs on both server and desktop.
- Years come only from MusicBrainz earliest official release, never source fallback.
- Dataset: assembled tracks 8,568,215; transitions 26,148,185; feature catalogue
  1,299,103 rows / 599,541 distinct MBIDs; feature transitions/context
  3,664,711 (train 2,567,166 / val 733,242 / test 364,303). Year null 2.0%.
- `train.ranker.data.prepare` now drops columns before imputation, median-fills
  only kept columns (10,908 cells in 1,620 tracks), and scales lowlevel with
  median/q84-q16. `clean_v2` (prep_clean2) full val R@1 .0750, test .0726;
  old `main42` on the same val .0669. See `train/ranker/RESULTS.md`.
- Current machine state: server repo branch `wip/data-cleanup`; desktop has
  `work/prep_clean2`, `work/runs/clean_v2`, and released model staging. Old
  `prep_clean`/`clean_v1` remain for comparison.

## 2026-12-14 — source-level resolution and rebuild

Read this before touching the build. Written 2026-12-14.

## What changed

**Resolution now lives in the source builds.** `data/transitions/sources/resolve.py`
provides `resolve()` (distinct `(artist, title, isrc)` keys, sequential passes:
source MBID preserved → ISRC → exact pair → stripped-title → first-artist →
artist-before-`&`) and `finalize()`, which resolves the freshly written
`plays.parquet` and fetches the AcousticBrainz delta for its MBIDs. Every radio
source's `build()` ends by calling `finalize(out)`, so the `mbid` column and the
AB fetch can never drift apart again. `resolve_mbids.py` is deleted.

`merge_radio` only carries `mbid` through (source parquets already have it);
KEXP and Deezer are kept from the previous assembled tables. `build_features`
dedupes `tracks.parquet` on `id` (preferring rows with an MBID) so a duplicate
input can no longer fan out transitions (the `thenorth` incident).

## Build result (2026-12-14)

Chain on the desktop: `merge_radio` → `fill_years` → `build_features` → `context_features`.

| | new | published `d4cc466` |
|---|---:|---:|
| assembled tracks | 8,640,380 (42 sources) | 7,230,627 (28) |
| assembled transitions | 26,642,426 | 18,313,055 |
| catalogue (`features/tracks.parquet`) | **1,091,481** × 668 cols | 796,937 |
| catalogue with year | 1,050,758 (96.3 %) | 771,288 (96.8 %) |
| feature transitions | 2,318,026 | — |
| context rows | **2,318,026** | 1,561,937 |
| — train / val / test | 1,624,446 / 464,106 / 229,474 | 1,094,969 / 312,632 / 154,336 |

Added stations contribute ~641 k context rows (srf3 109 k, virus 104 k, thenorth
85 k, bffm 78 k, ksds 72 k, srf1 52 k, wwfm 31 k, wrti 31 k, krcb 22 k, wemu
20 k, ksut 20 k, wdet 7 k, kpr 6 k, weaa 3 k); the 28 published stations grew
+7.3 %. Mean `ctx_len` is 1.642 vs 1.679 published and full-6 share 2.8 % vs
3.4 % — more rows, slightly shorter contexts.

Years: 40,723 catalogue rows have no year; those MBIDs are absent from `mb/recording_years.parquet`
(0/40,723 matched) and the source reported no release year either.

## AB / MB data (server)

- `lowlevel_cache.sqlite`: 2,526,xxx MBIDs, **909,687 with payloads**.
- `lowlevel_numeric.parquet` and `lowlevel_vectors.parquet`: both **909,687**
  rows, unique mbid, 528 / 240 columns, rebuilt 2026-12-14. The cache is the
  source of truth; rebuild both whenever payloads change (clear the parts dirs
  first — stale shards caused a 1.46M-row table once).
- MB tables under `/media/spica-cache/mb/`.

## ABC (fixed 2026-12-14)

Triple J stopped at 2022-12-30 because the module CLI default `--end` is
`2022-12-31`; backfilled 2023-01-01 → 2026-12-14 (+458,474 plays). The API
answers some requests fast and dribbles others at ~17 KB/s: `_page` streams with
a 4 s budget and retries (12 attempts), raising `PageFailed` instead of caching
a half-read day; `BATCH = concurrency * 3` to bound in-flight bodies.
`compact()` now streams one day at a time (old `fetchall()` would OOM on 31 GB);
the server cache was compacted 31 GB → 272 MB. `abc/plays.parquet`: 2,922,231
plays (abc 1,343,710, abcdoublej 1,578,521).

## Known gotchas

- Run allocation-capable commands under
  `systemd-run --user --scope -p MemoryMax=… -p MemorySwapMax=0`; never scan
  `lowlevel_cache.sqlite` payload blobs uncapped (an unbounded scan on the
  14 GB server killed it once). Counting payload rows takes ~14 min (full scan).
- `build_features` peak ~11.4 GB (desktop); `--memory-limit 10GB --threads 4`
  worked. `merge_radio` peak ~4.4 GB (4 min). `fill_years` hardcodes 2 GB in
  DuckDB; delete/rename `features/tracks.parquet` before rebuilding or its
  legacy sync block OOMs.
- WXYC has 1,504 duplicate `(station, airdate, pid, position)` rows (0.09 %,
  7-day window overlap) — harmless for now.
- Desktop sleeps after 120 s: wake with `wakeonlan d8:5e:d3:4c:17:2c` and set
  `sleep-inactive-ac-timeout 0` during work.
- The desktop copy of the sources (`~/spica-ml/data/data/*/plays.parquet`) is
  where resolution ran; the server worktree copy may lag behind. Build outputs
  live under `~/spica-ml/data/data/output/`.

## Rebuild

`./rebuild_features.sh` (code at repo root) or the four modules manually:
`merge_radio` → `fill_years` → `build_features --memory-limit 10GB --threads 4`
→ `context_features`. Do not pipe stages through `tail`; check exit codes.
