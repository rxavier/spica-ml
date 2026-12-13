# Intermediate datasets

Processed data lives on Hugging Face:
https://huggingface.co/datasets/rxavier/spica-transitions

This document describes how the intermediate files are produced.

Sources are **KEXP**, **Deezer editorial playlists**, **BBC radio** (6 Music,
Radio 1, Radio 2), **WXYC** (Chapel Hill college radio), **ABC** (Triple J,
Double J), **NTS** (DJ shows with offset-timestamped tracklists), **WMBR** (MIT
freeform), **WFMU** (US freeform) and **Spinitron** community stations (13
stations, mostly bop/blues/world). BBC 1Xtra and the Asian Network use the same
route but were rejected on measured yield, as was the rest of the candidate
list; [`docs/scrape-attempts.md`](docs/scrape-attempts.md) has the evidence.

The Current is not part of the dataset: it is a tight rotation (28k distinct
tracks over 800k plays, 270 artists covering half of them) and including it cost
22% on KEXP and 42% on Deezer, while adding nothing to KEXP when trained on its
own.

## Repository layout

```text
data/
  common/          ab/  mb/  config.py      shared AB/MB enrichment
  transitions/     sources/  build/          the radio archive corpus
  tags/            the Spotify-attribute builder
  data/            ab/  mb/  output/        local artifacts, git-ignored
train/
  common/          artist splits, metrics, tabular students
  ranker/          the next-track ranker
  tagger/          the vibe taggers
```

Modules are run from the repository root as `data.*` and `train.*` packages.

## Pipeline

```text
KEXP API / Deezer API
        -> source/
MB core + derived dumps
        -> source/mb/
AcousticBrainz API/data
        -> source/ab/
        -> source/bbc/         ordered programme tracklists (segments.json)
        -> source/wmbr/        freeform show playlists (TrackBlaster HTML)
        -> source/wfmu/        freeform show playlists (archive timestamps)
        -> source/spinitron/   community station logs (bop, blues, world)
        -> output/             assembled: source-keyed tracks, years, MBIDs
        -> output/features/    joined with lowlevel features; plays collapsed to recordings
        -> output/context/     context/positive rows, split 70/20/10
```

The stages are one tree rather than separate directories, because each is the
previous one joined with more data:

| path | one row per | contents |
|---|---|---|
| `output/tracks.parquet` | track | source-keyed metadata, MB year, genres |
| `output/tracks_unresolved.parquet` | track | failed MBID resolution — the join worklist |
| `output/transitions.parquet` | adjacent pair | sequence membership, no split |
| `output/features/tracks.parquet` | recording | the above, plus 527 lowlevel dims and 133 vector means |
| `output/features/transitions.parquet` | adjacent pair | sequences broken at missing features, split assigned |
| `output/context/{train,val,test}.parquet` | position | context window + positive |

## Source tables

### `source/kexp/plays.parquet`

- Producer: `sources.kexp.fetch()`
- Input: KEXP v2 API
- Output: one row per play
- Key fields: `id`, `airdate`, `show_id`, `song`, `artist`, `recording_id`, `release_date`, `artist_ids`
- SQLite intermediate: `data/kexp.sqlite` (`raw_pages`, `plays`); ingestion cache only, not published

### `source/deezer/{playlists,tracks}.parquet`

- Producer: `sources.deezer.run()`
- Input: Deezer editorial playlists
- Output: playlist metadata + ordered track rows with ISRC
- SQLite intermediate: `data/deezer.sqlite`
- User-created public playlists are excluded
- ISRC→MBID resolution is external to this source export

### `source/mb/recordings.parquet`

- Producer: `mb.mb_recordings`
- Input: MusicBrainz core dump
- Output: 41.1M recording rows (`mbid`, `title`, `artist`, normalized keys)
- Used for artist/title MBID resolution

### `source/mb/recording_years.parquet`

- Producer: `mb.mb_years`
- Input: MB `release`, `release_country`, `medium`, `track`, `recording`, `release_status`
- Output: recording MBID → earliest official release year
- The station-reported release year is used only when MusicBrainz has none
  (`fill_years` coalesces; see the year note below)

### `source/mb/recording_genres_full.parquet`

- Producer: `mb.mb_genres`
- Input: MB `genre`, `tag`, `recording_tag`, `recording`
- Output: recording MBID → top 6 genre tags + vote sum

### `source/mb/artist_genres_full.parquet`, `artist_genres_alias_full.parquet`

- Producer: `mb.mb_genres`
- Input: MB `artist_tag`, `artist`, `artist_alias`
- Output: artist MBID → top 6 genres; alias name → top 6 genres

### `source/mb/release_group_tracks.parquet`

- Producer: `mb.mb_release_groups --wanted <parquet>`
- Input: MB `release`, `release_group`, `medium`, `track`, `recording`, `artist_credit`
- Output: release-group GID → release → recording MBID + title
- Only the release groups listed in `--wanted` are extracted; building the whole
  dump would be millions of rows
- Kept for a source that carries only an album id (The Current used to). KEXP
  resolves by recording MBID and Deezer by ISRC, so neither needs it

### `source/ab/highlevel_full.parquet` (retired)

The 71 high-level classifier dims are no longer part of the build: they were
model input until `v9-nohl`, and their only remaining use was artist/genre
negative mining, which has been removed. `ab.ab_highlevel` and the cache are
gone; published `v9` artefacts still carry `hl_*` columns. Rebuilding the
catalogue from this tree produces `ll_*` only.

### `source/ab/lowlevel_full.parquet`

- Producer: `ab.ab_lowlevel` + `flatten_lowlevel`
- Input: AcousticBrainz low-level API
- Output: MBIDs × full low-level vectors
- Cache: `data/ab/lowlevel_cache.sqlite`
- `data/ab/lowlevel_numeric.parquet` is the 527 numeric scalar columns extracted
  from it, keyed by MBID; `build_features` joins it into the catalogue, so the
  published tracks table carries both AB levels. 85 of those 527 are undefined on
  99% or more of tracks — they are constant once filled, so `prepare` leaves them
  out of the array it feeds the model. The catalogue keeps all 527

### `ab/lowlevel_vectors.parquet`

- Producer: `data.common.ab.lowlevel_vectors` (sharded: `--shard k --shards n`,
  then `--merge`)
- Input: the AB lowlevel payload cache (`lowlevel_cache.sqlite`)
- Output: **one row per mbid** with the vector and categorical fields the scalar
  flattener drops: `hpcp`, `thpcp`, `chords_hist`, `mfcc`, `gfcc`, `barkbands`,
  `erbbands`, `melbands`, `sc_coeffs` (means) plus the key/chord strings
- 240 columns; 527,214 rows at the time of writing
- Used by `train.ranker.data.prepare` when `SPICA_AB_VECTORS` points at it; the
  ranker's optional vector block reads 133 of those dims (the timbre envelope)

## Assembled dataset

### `source/bbc/plays.parquet`

- Producer: `sources.bbc fetch` then `sources.bbc build`
- Input: daily schedules for 6 Music / Radio 1 / Radio 2 -> programme pids ->
  `/programmes/<pid>/segments.json`
- Output: 4,054,847 music segments over 155,435 programmes, 2010-2022
  (bbc6 1,318,257 · bbc1 1,576,532 · bbc2 1,160,058)
- 1Xtra and Asian Network share the route and their pids are kept in the module,
  but they are no longer defaults: measured yield 1.27 and 0.00 usable
  transitions per 100 plays
- Ordered by `version_offset` (seconds into the broadcast); `duration` and
  `gap_next` are kept, because a large gap means an unlisted track played between
- Cached verbatim in `bbc/bbc.sqlite` (schedules by date, segments by pid)

### `source/wmbr/plays.parquet`

- Producer: `sources.wmbr fetch` then `sources.wmbr build`
- Input: `track-blaster.com/wmbr/` index (100 playlists per page, 613 pages
  advertised, 1984 -> present) and one HTML page per show episode
- Output: 60,363 playlists, 1,267,413 plays over 1984–2026
- One show episode per sequence; rows are already in play order
- From roughly 2000 each row carries an absolute `fulltime`, so `gap_next` is
  the interval between consecutive *starts*; older shows have no timestamps and
  get gap 0, preserving the order
- `Misc` tags are kept: `BED` rows (track under DJ talk) are dropped, the WXYC
  `entry_type` equivalent. No ISRC or MBID; resolution is the artist/title join
- Cached verbatim in `wmbr/wmbr.sqlite` (index pages, playlists)

### `source/wfmu/plays.parquet`

- Producer: `sources.wfmu fetch` then `sources.wfmu build`
- Input: server-rendered pages: `/playlists` (program aliases),
  `/playlists/<ALIAS><YEAR>` (that year's show ids) and `/playlists/shows/<id>`
  (the songs table). Covers WFMU and its three streams (Give the Drummer Radio,
  Sheena's Jungle Room, Rock'n'Soul Ichiban)
- Output: 888,968 plays over 19,986 shows, 2009–2026
- Each row carries an **approximate offset into the archive MP3**, so `gap_next`
  is start-to-start on a real clock and dead air between tracks is cut by the
  assembled window, [0, 900] s. A show with no archive MP3 has no offsets: its
  rows keep document order with gap 0, like WMBR before 2000
- `Music behind DJ: <artist>` beds are dropped, as are rows with no artist or
  title
- No ISRC or MBID; resolution is the artist/title join
- Show pages are parsed at fetch time and not cached (~330 KB each, and the
  archive is a few hundred thousand shows)

### `source/spinitron/plays.parquet`

- Producer: `sources.spinitron fetch` then `sources.spinitron build`
- Input: `spinitron.com/<STATION>/calendar-feed` (JSON, <=45-day windows) and one
  server-rendered page per airing at `/<STATION>/pl/<id>`
- Stations are chosen by repertoire, not by platform. Bop/blues/world catalogues
  land in AcousticBrainz; modern urban ones do not. The ingested set is 13
  stations: WQSV, WEVL, KUAA, KBEM, KCSM, KKUP, KPOO, KSVR, KTUH, KUYI, KZUM,
  WDCB, WZRD. The CLI defaults to the three with the best measured yield (WQSV
  hard bop, WEVL blues/roots, KUAA world); `--all-stations` sweeps the directory
- Output: 7,671,207 plays over 291,997 airings, 2013-2026, in 13 stations
- One airing per sequence, spins in document order. `gap_next` is start-to-start
  on a minute clock, so the assembled run window is [0, 600] s
- The feed carries the airing start with a UTC offset, so no timezone table is
  needed; a show that crosses midnight is rolled forward by clock order
- No duration, ISRC or MBID. `category` is set by only some stations; it is kept
  in SQLite but never relied on
- Most stations log through ACRCloud, which fingerprints the broadcast: talk and
  station IDs never appear, but an unrecognised record is silently absent, so two
  logged rows can hide a track between them
- Cached verbatim in `spinitron/spinitron.sqlite` (feeds, pages), compacted to
  the parsed plays

Measured yield (two independent months of 2024, strict adjacency): WQSV **10.7
usable transitions per 100 plays**, WEVL 6.6, KUAA 6.0. Hip-hop/R&B stations run
at 0.6-0.9 and are not worth ingesting. The full table is in
[`docs/scrape-attempts.md`](docs/scrape-attempts.md).

### `source/wxyc/plays.parquet`

- Producer: `sources.wxyc fetch` then `sources.wxyc build`
- Input: `api.wxyc.org/flowsheet/range`, 7-day windows (the API caps at 8)
- Output: 1,676,461 plays over 57,273 shows, 2004-2023
- Ordered by `play_order` within a `show_id`; `entry_type` filters out talk
- No durations, so `gap_next` is the interval between consecutive *starts*

### `source/abc/plays.parquet`

- Producer: `sources.abc fetch` then `sources.abc build`
- Input: `music.abcradio.net.au/api/v1/plays/search.json`, paged 100 at a time,
  `station=triplej|doublej` (the parser is station-agnostic; airdate is keyed
  per station in the cache)
- Output: 2,463,757 plays over 2014–2026 — Triple J 885,236 (2014-2022) and
  Double J 1,578,521 (2014-2026, still publishing)
- Double J ran at 4.18 usable transitions per 100 plays against Triple J's 2.35,
  because it is an adult-alternative catalogue rather than a new-music rotation
- Ordered by `played_time`; no programme grouping, so a day is the unit and the
  merge splits it where the silence between tracks exceeds two minutes
- Titles are dedecorated: `Song [Ft. Someone]` keeps its recording identity
  (version markers like `(Live)` are left alone)

### `source/nts/plays.parquet`

- Producer: `sources.nts fetch` then `sources.nts build`
- Input: NTS's unofficial v2 API. Show aliases come from the sitemaps (the shows
  listing stops at offset 1,008); episodes are paginated per show, and each
  episode has a tracklist whose entries carry the seconds offset into the mix
- Output: 1,497,395 plays over 76,048 episodes from 1,833 shows
- Ordered by the tracklist. Older episodes carry no offsets: their consecutive
  tracks get gap 0, because the order is still a real sequence, while timed
  entries get the true gap
- 20.4% of entries carry an ISRC, which `resolve_mbids` uses ahead of the
  title/artist join

### `output/transitions.parquet`

- Producer: `dataset.build_dataset`
- Input: KEXP plays, Deezer playlists
- Fields: `source`, `sequence_id`, `position`, `prev_id`, `next_id`, `same_artist`
- **No split column.** Splits are assigned in `build_features`, over whole
  sequences, once tracks without features have been dropped — an earlier
  year-based split existed here and was overwritten downstream, which made the
  column misleading.
- `build_dataset` writes 5,370,615 rows (KEXP 2,078,337 · WXYC 915,328 · BBC 6
  Music 702,038 · Radio 1 758,873 · Radio 2 498,864 · Deezer 77,847 · ABC
  345,155); `merge_radio` drops every radio source and rebuilds it from plays,
  which takes the assembled table to **18,313,055** transitions over 2,513,699
  sequences from 28 sources

### `output/tracks.parquet`

- Producer: `dataset.build_dataset`
- `build_dataset` writes 2,851,037 source-keyed tracks (KEXP 1,742,145 · WXYC
  441,742 · BBC 6 Music 239,541 · Radio 1 205,382 · Radio 2 102,862 · Deezer
  59,558 · ABC 59,807); after `merge_radio` the table is **7,230,627** tracks
- Fields include artist/title/album/year/MBID/ISRC/genres/genre_source
- `tracks_unresolved.parquet` holds the tracks whose MBID could not be resolved

## Feature dataset

### `output/features/tracks.parquet`

- Producer: `dataset.build_features`
- Input: assembled tracks/transitions and the AB lowlevel table
- Output: **796,937 recordings** over 490,972 MusicBrainz recordings (KEXP
  161,985 · WMBR 99,922 · NTS 76,719 · WXYC 73,775 · KTUH 41,381 · 6 Music
  34,099 · KKUP 33,323 · KZUM 28,842 · WFMU 23,619 · WEVL 22,757 · KUAA 22,513 ·
  … 28 sources in total), 668 columns
- **One row per `(source, recording)`**, id = `<source>:<mbid>`. Ingest keys a
  track by its play id whenever KEXP had no `recording_id` at fetch time — 73%
  of plays, and essentially all of them before 2020 — so one recording was spread
  over many rows until MBID resolution gave it an identity. Those rows are
  indistinguishable to a ranker (same MBID means the same feature vector), so
  they are collapsed here: 1,103,318 play rows become 796,937 recordings.
  Transitions that are back-to-back plays of one recording become self-transitions
  and are kept — a station repeating a track is real
- Columns: metadata (`id`, `source`, `artist`, `title`, `album`, `year`, `mbid`,
  `genres`), 527 `ll_*` lowlevel dims, and the **133 vector means** the ranker
  reads (`mfcc` 13, `gfcc` 13, `barkbands` 27, `erbbands` 40, `melbands` 40),
  joined from `ab/lowlevel_vectors.parquet`. 668 columns in total
- A track survives only if its MBID has a lowlevel vector. A missing vector block
  does not drop the track: the trainer zeroes it and flags it
- The 71 `hl_*` high-level classifiers are **not** in this build. They were model
  input until `v9-nohl`, and their only other use (artist/genre negative mining)
  was removed with the `ab_highlevel` module
- Year is the MusicBrainz earliest-official release year where one exists, else
  the source-reported release year (KEXP `release_date`, WXYC `release_year`),
  else null. Album is carried here; the context rows do not include it

### `output/features/transitions.parquet`

- Producer: `dataset.build_features`
- Input: assembled transitions, restricted to tracks with features
- Sequences are **broken wherever a track lacks features**; runs shorter than 2
  are dropped, so 18,313,055 assembled transitions become **1,561,937** — the
  radio sources run at 5.3 usable transitions per 100 plays overall, against 11.4
  for the AcousticBrainz-covered sources that made up the first release
- Ids are rewritten to `<source>:<mbid>` here, so transitions name recordings
- Split assigned here: `crc32("<source>|<sequence>") % 10` → `<7` train, `<9` val,
  else test (70/20/10 by sequence, not by row)
- Sequence ids carry a run suffix (`<sequence>:<run>`) because of the breaks

### `output/context/{train,val,test}.parquet`

- Producer: `dataset.context_features`
- Input: feature transitions + feature tracks
- One row per position: up to 6 preceding tracks (`ctx_ids`) and the positive
  next track (`pos_id`), with ids, years and genres for both
- No feature vectors: the catalogue holds them once and the trainer joins through
  `ctx_pool`/`pos_pool`, so context rows stay ids-and-metadata only
- No negatives are materialised: mining them is the trainer's job
- Context is truncated at the first track missing from the catalogue; a track
  lacking artist or title drops the row
- `pos_year` and the entries of `ctx_year` are null only when neither the
  earliest official MusicBrainz year nor a source-reported release year exists —
  3.0% of training rows, concentrated in the stations that report no release
  metadata at all. A missing year never breaks the sequence: it is a metadata
  gap, not evidence about adjacency

| split | rows |
|---|---:|
| train | 1,094,969 |
| val | 312,632 |
| test | 154,336 |

## Rebuild

There are two entry points, because the first stage needs data that is not
shipped with the code.

**From the sources** (needs the KEXP database and the Deezer tables under
`data/data/` — both were deleted after the 2026 build, so in practice only the
BBC step below is re-runnable from scratch):

```sh
uv run --project data python -m data.transitions.build.build_dataset
uv run --project data python -m data.transitions.build.resolve_mbids
cp data/data/output/tracks_resolved.parquet data/data/output/tracks.parquet
uv run --project data python -m data.transitions.build.fill_years
uv run --project data python -m data.transitions.build.recover_source_years   # refill years the old build dropped
```

**From the assembled dataset** (only `output/transitions.parquet`,
`output/tracks.parquet` and the AB parquets are required — this is the part that
still runs on a machine without the sources):

```sh
uv run --project data python -m data.transitions.build.merge_radio         # every radio source -> output/
uv run --project data python -m data.transitions.build.resolve_mbids       # -> output/tracks_resolved.parquet
cp data/data/output/tracks_resolved.parquet data/data/output/tracks.parquet
uv run --project data python -m data.transitions.build.fill_years
uv run --project data python -m data.transitions.build.recover_source_years   # refill years the old build dropped
uv run --project data python -m data.transitions.build.build_features      # output/ -> output/features/
uv run --project data python -m data.transitions.build.context_features    # -> output/context/
```

`merge_bbc` is separate because `build_dataset` reads the KEXP SQLite and the
Deezer export, and both are gone; it appends BBC to the assembled tables instead.
A programming run breaks wherever `gap_next` is missing or outside [-2, 120]s.

### `rebuild_features.sh`

The five stages above are also wrapped in one script, in the order they must run:

```sh
./rebuild_features.sh                  # all stages
SKIP_RESOLVE=1 ./rebuild_features.sh   # reuse an existing tracks_resolved.parquet
PYTHON=/path/to/python ./rebuild_features.sh
```

`fill_years` sits between the `cp` and `build_features`; skipping it costs most of
the catalogue its year, because the resolved table only carries source-reported
years. `recover_source_years` is **not** part of the chain: it only repaired years
the old `fill_years` had discarded, and recovers nothing from a clean rebuild.

Fingerprint of the current build — compare after a rebuild:

| | |
|---|---:|
| catalogue (`output/features/tracks.parquet`) | 796,937 rows x 668 columns (527 `ll_`, 133 vectors) |
| catalogue rows with a year | 771,288 |
| context rows | 1,561,937 (train 1,094,969 / val 312,632 / test 154,336) |

Canonical copies on the server: `data/data/output/{features,context}` for the
tables, and the training arrays at `$SPICA_PREP`
(schema `ll527-vec133-v1`).

The sources themselves are fetched with per-module CLIs, each resuming from its
SQLite cache: `python -m data.transitions.sources.kexp --end <play offset>` and
`python -m data.transitions.sources.deezer` for the two API sources, and the
`fetch` / `build` / `compact` steps of `sources.bbc`, `sources.wxyc`,
`sources.abc` and `sources.nts`.

Upstream MB and AB tables, run once per dump:

- `uv run --project data python -m data.common.mb.mb_recordings`
- `uv run --project data python -m data.common.mb.mb_years`
- `uv run --project data python -m data.common.mb.mb_genres`
- `uv run --project data python -m data.common.ab.ab_lowlevel fetch`
- `uv run --project data python -m data.common.ab.flatten_lowlevel`

Dumps default to `~/spica-dumps`; override with `SPICA_DUMP_DIR`.
