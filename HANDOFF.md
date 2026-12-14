# Handoff — source-level resolution rewrite

Written after the merge-stage resolution caused three bad builds in a row.
Read this before touching anything.

## The decision

**Resolution moves to the source builds.** Each source's `build` resolves its
*distinct* `(artist, title, isrc)` keys against the MB index and writes `mbid`
into its own `plays.parquet`; immediately afterwards it fetches AB for the MBIDs
that are new to `lowlevel_cache.sqlite`. `merge_radio` becomes a concatenation.
`resolve_mbids` leaves the chain.

Reasons, in order: resolution and AB fetch can never be out of step again (a
track resolved after a fill currently just disappears); resolution runs over
distinct keys (Cadence: ~500 k) instead of every play (9 M); and no stage after
the sources needs a wide join at all.

Do this **one source at a time**, verify counts, then move on. No chained
commands, no `| tail` (it hides exit codes), no 5-way joins.

## Current state (2026-12-14)

- Worktree: `/home/rafael/.local/share/opencode/worktree/ea3c98/sources-expansion`,
  branch `wip/sources-expansion`, pushed.
- `data/data` → symlink to `/media/spica-cache/work-data` (all stores + plays).
- Assembly tables on disk: `output/tracks.parquet` 9,076,956 rows (resolved,
  years filled), `output/transitions.parquet` 27,939,592.
- **`output/features` and `output/context` are NOT trustworthy.** The last build
  produced 59,048,344 transitions from 27.9 M assembled — a fan-out in
  `build_features` (see below). `context` was killed. Treat them as absent.
- Published dataset (HF `rxavier/spica-transitions`, commit `d4cc466`) for
  comparison: 796,937 recordings / 1,561,937 transitions / context
  1,094,969 · 312,632 · 154,336.

## Known-broken, and why

- **`build_features` fans out.** Assembled `tracks.parquet` has one row per
  *play* but ids repeat per (source, artist, title) key; `ok_ids` joins positions
  to `tk` on id, so every position matches every play of that track. 27.9 M in,
  59 M out. This is an artefact of the old architecture and disappears when
  resolution moves to the sources — but do not run it again as-is.
- **A station missing from `GAP` duplicates itself.** The kept filter is
  `source NOT IN GAP`, so an unlisted station is kept from the previous output
  *and* rebuilt from its plays. `thenorth` reached 986 % of its play count this
  way. Unknown stations are now fatal in `merge_radio`.
- **AB `*_parts` directories are build scratch.** `lowlevel_vectors --merge`
  globs `shard*/*.parquet`, so stale shards produced 1,464,401 rows for 887,292
  MBIDs and fanned the catalogue out. Clear the parts dirs before every rebuild.
- **DuckDB `memory_limit` is not monotone.** `resolve_mbids` at 8 GB died
  ("failed to pin block") where 3 GB on the server had spilled and succeeded.
  Give big joins a *smaller* budget and let them spill.

## AB / MB data

- Cache: `/media/spica-cache/ab/lowlevel_cache.sqlite` — 2.1 M MBIDs, **887 k
  with payloads**, 1.27 M confirmed empty, ~3.2 k failed and retryable.
- `lowlevel_numeric.parquet` 887,292 rows (unique mbid), `lowlevel_vectors.parquet`
  887,292 rows (unique, after clearing stale shards). Both have `.prev` copies.
- Fetcher: `python -m data.common.ab.ab_lowlevel fetch --concurrency 8`. It reads
  `output/tracks.parquet` for MBIDs and batches 25 per request with
  `recording_ids=a;b;c`. **It must be re-run after any resolution change** — that
  is exactly the trap this rewrite removes.
- MB: `/media/spica-cache/mb/{recordings,isrc_map,recording_years,
  recording_genres_full,artist_genres_full,artist_genres_alias_full}.parquet`.

## Sources (plays / measured yield per 100 plays)

`cadence` 6.9 M · `spinitron` 7.67 M · `bbc` 4.05 M · `nts` 1.5 M · `wxyc` 1.62 M
· `abc` 2.46 M (triple j + double j) · `wmbr` 1.27 M · `wfmu` 0.89 M · `ksds`
971 k · `bffm` 536 k · `srg` 5.85 M (srf3 3.70, virus 3.44, srf1 1.42).
Best yields: necessary anchor points — wqsv 10.7, thenorth 9.19, bffm 8.39,
krcb 7.25, wdet 6.82, ksut 8.08, wmbr 8.15.

Rejected and excluded (do not re-add): `srp2` (0.29) `wshu` (0.16) `wqcs` (0.04)
`wwfm2` `wosu` `wcrb` `wmht` `kpbs` `wuft` `wysu` `wysu2` `wrti2` `kbia` `kbia2`
`musikwelle`. Classical fails at 0.00–4 % everywhere; foreign-language titles fail
(Sveriges Radio).

Cadence-specific: `SKIP_PROGRAMS` drops the Jazz 24 relay on wemu and the
syndicated World Cafe / Undercurrents copies on ksut/krcb/kutx (thenorth keeps
the one copy). `CHANNELS` has 25 ids; the twelve found by the homepage sweep and
`thenorth` are the useful ones.

## Order of work

1. `cadence` first (biggest, simplest keys): add a resolve step to its `build`,
   write `mbid` into `plays.parquet`, fetch the AB delta, verify
   (plays rows unchanged, mbid coverage sane, AB cache grows).
2. Then `bffm`, `srg`, `ksds`, `spinitron`, `wfmu`, `wmbr`, `wxyc`, `nts`, `abc`,
   `bbc` — same pattern, one at a time.
3. `merge_radio`: drop resolution entirely; expect the assembled table to carry
   `mbid` already.
4. `build_features`: simplify to gating + collapsing (no resolution);
   `resolve_mbids` is deleted.
5. Rebuild, compare against HF.

## Conventions

- Every allocation-capable command runs inside
  `systemd-run --user --scope -p MemoryMax=<n> -p MemorySwapMax=0`.
- One stage per command; check the exit code; never pipe a stage through `tail`.
- Desktop: `~/spica-ml` (code + data + `run_chain.sh`, `memrun.py`). Idle suspend
  is 120 s: `gsettings set org.gnome.settings-daemon.plugins.power
  sleep-inactive-ac-timeout 0` before long work, restore after; wake with
  `wakeonlan d8:5e:d3:4c:17:2c` from the server.
- Server: 14 GB (2×8 GB SODIMM, both slots full, 32 GB max). Builds that need
  more than ~5 GB free belong on the desktop.
