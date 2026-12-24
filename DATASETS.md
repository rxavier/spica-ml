# Intermediate datasets

Processed data lives on Hugging Face:
https://huggingface.co/datasets/rxavier/spica-transitions

This document describes how the intermediate files are produced.

Sources are **KEXP**, **BBC radio** (6 Music, Radio 1, Radio 2), **WXYC**
(Chapel Hill college radio), **ABC** (Triple J, Double J), **NTS** (DJ shows
with offset-timestamped tracklists), **WMBR** (MIT freeform), **WFMU** (US
freeform, 2000–2026), **KSDS** (jazz/blues), **WREK** (Georgia Tech freeform),
**WPFW** and **WSLR** (Confessor community logs), **WUVT** (Virginia Tech),
**Echoes** (ambient/world/electronic programme), **Hearts of Space** (ambient
programme), **BFFM**, the Swiss public stations **SRF 1 / SRF 3 / SRF Virus**,
12 **NPR Cadence** stations (WBGO, KUTX, WYEP, WRTI, WEMU, KRCB, WWFM, KSUT,
WEAA, KPR, WDET, The North 103.3) and 13 **Spinitron** community stations
(mostly bop/blues/world).
**Deezer** and **Jazz24** were removed as non-DJ/editorial sources in the
2026-12-23 rebuild. BBC 1Xtra and the Asian Network use the same route but were
rejected on measured yield, as was the rest of the candidate list;
[`docs/scrape-attempts.md`](docs/scrape-attempts.md) has the evidence.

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
        -> source/wrek/        WREK daily archive (old-site playlist mirror)
        -> source/confessor/   WPFW / WSLR daily playlists
        -> source/wuvt/        WUVT date/set archive (exact timestamps)
        -> source/echoes/      Echoes programme posts (WordPress track tables)
        -> source/hos/         Hearts of Space programme API
        -> source/spinitron/   community station logs (bop, blues, world)
        -> source/<name>/plays.parquet  built plays, each carrying its resolved mbid
           (sources.resolve resolves distinct keys and fetches the AB delta)
        -> output/             assembled: source-keyed tracks, years, MBIDs
        -> output/features/    joined with lowlevel features; plays collapsed to recordings
        -> output/context/     context/positive rows, split 70/20/10
```

The stages are one tree rather than separate directories, because each is the
previous one joined with more data. `output/tracks.parquet` is the previous
assembled table (KEXP and Deezer are kept from it; every radio station is
dropped and rebuilt from its `source/<name>/plays.parquet`).

| path | one row per | contents |
|---|---|---|
| `output/tracks.parquet` | track | source-keyed metadata, MB year, genres, mbid |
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
  `/playlists/<ALIAS>` (direct show listings, plus year pages for legacy
  programs) and `/playlists/shows/<id>` (the songs table). Covers WFMU and its
  three streams (Give the Drummer Radio, Sheena's Jungle Room, Rock'n'Soul
  Ichiban)
- Output: 3,962,843 plays over 125,076 non-empty shows, 2000–2026 (136,026
  cached show pages including empty/automation days)
- Each row carries an **approximate offset into the archive MP3**, so `gap_next`
  is start-to-start on a real clock and dead air between tracks is cut by the
  assembled window, [0, 900] s. A show with no archive MP3 has no offsets: its
  rows keep document order with gap 0, like WMBR before 2000
- `Music behind DJ: <artist>` beds are dropped, as are rows with no artist or
  title
- No ISRC or MBID; resolution is the artist/title join
- `fetch` follows direct `/playlists/shows/<id>` links from program pages (most
  programs have no year pages; this recovered ~105k shows) plus pre-2017 year
  pages for legacy programs. Parsed plays are stored incrementally in
  `wfmu/wfmu.sqlite`; show pages are not cached
- `build` streams SQLite plays to parquet in 100k-row batches (not a giant
  Python dict list)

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

### `source/wrek/plays.parquet`

- Producer: `sources.wrek fetch` then `sources.wrek build`
- Input: `old.wrek.org/playlist/` frozen HTTrack mirror: one HTML page per day
  (`index<md5(timestamp=ts)[:4]>.html?timestamp=<ts>`, ts advancing by 86400)
- Output: 1,364,317 plays over 7,053 days, 2005-01-01 → 2024-07-27 (95 outage
  days absent); WREK 91.1 Atlanta freeform
- Page rows are newest-first; reversed to chronological order per day. Fields:
  clock minute, title, artist, album, format (station genre bucket), label
- No durations: `gap_next` is start-to-start in seconds; assembled window
  `[0, 900]` s (minute clock; 97.5% of gaps pass)
- No ISRC/MBID; resolution is the artist/title join
- Cached verbatim in `wrek/wrek.sqlite` (one body per day)

### `source/confessor/plays.parquet`

- Producer: `sources.confessor fetch` then `sources.confessor build`
- Input: POST `https://confessor.<host>/playlist/pl_daylist.php` with
  `dte=MM/DD/YYYY` for WPFW (`wpfw`: 2014→2021) and WSLR (`wslr`: 2016→2021)
- Output: 743,761 plays over 30,684 airings (WPFW 467,215 / 26,468; WSLR
  276,546 / 15,042)
- A day is split into `<div class="showName">` blocks; each block is its own
  sequence (`pid = <airdate>#<block>`). Rows: minute clock, artist, song title,
  album, label. `Show Start / Talk` rows and blank rows break adjacency
- No durations: `gap_next` is start-to-start; assembled window `[0, 600]` s
- Cached verbatim in `confessor/confessor.sqlite` (one day page per station-day)

### `source/wuvt/plays.parquet`

- Producer: `sources.wuvt fetch` then `sources.wuvt build`
- Input: `wuvt.vt.edu/playlists/date/YYYY/M/D` (UTC day listing) → one HTML
  page per DJ set `/playlists/set/<id>`; `Automation` sets are skipped
- Output: 4,884 cached date pages; 29,664 human sets / 739,207 plays,
  2008-04-30 → 2021-12-30 (109 archive dates missing)
- Set rows carry exact UTC `<time datetime>` values; `gap_next` is
  start-to-start, assembled window `[0, 900]` s. Fields: timestamp, artist,
  track, album
- `fetch` stores date pages plus parsed sets/plays in `wuvt/wuvt.sqlite`;
  crawler uses a bounded worker pool (not 29k concurrent tasks)

### `source/echoes/plays.parquet`

- Producer: `sources.echoes fetch` then `sources.echoes build`
- Input: WordPress REST `echoes.org/wp-json/wp/v2/posts` month windows, filtered
  to `Echoes Program` posts carrying a playlist `<table>`
- Output: 3,321 programme posts / 71,512 plays over 17,433 break-bounded
  segments, 2010-01-05 → 2021-12-31
- Table rows: half-hour start offset, artist, song, album. Breaks / segment
  announcements / half-hour headers split sequences (`pid = <post_id>#<seg>`);
  `gap_next` is start-to-start inside a segment, assembled window `[0, 900]` s
- Cached in `echoes/echoes.sqlite` (`months`, `posts` bodies)

### `source/hos/plays.parquet`

- Producer: `sources.hos fetch` then `sources.hos build`
- Input: `https://api.hos.com/api/v1/programs/browse?yearFrom=…&yearTo=…`
  yearly indexes plus `/programs/<id>` details, with the public web-app Basic
  token; 1990–2021 indexes (details reach back to 1983 via earliest `airDates`)
- Output: 1,153 programmes / 12,763 plays, 1983-01-01 → 2021-12-31
- Tracks sorted by `startPositionInStream`; fields include duration. `gap_next`
  is the true silence gap `next_start - (start + duration)`, assembled window
  `[-2, 120]` s; airdate is the earliest `airDates` entry
- Cached in `hos/hos.sqlite` (year index bodies + programme JSON)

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
- Output: 2,922,231 plays over 2014–2026 — Triple J 1,343,710 (2014-2026, still
  publishing) and Double J 1,578,521 (2014-2026, still publishing)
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
  345,155); `merge_radio` drops every radio source and rebuilds it from the
  per-source plays (which already carry their resolved `mbid`), keeping KEXP and
  Deezer — the current assembled table is **26,642,426** transitions over
  **3,018,806** sequences from 42 sources

### `output/tracks.parquet`

- Producer: `dataset.build_dataset`
- `build_dataset` writes 2,851,037 source-keyed tracks (KEXP 1,742,145 · WXYC
  441,742 · BBC 6 Music 239,541 · Radio 1 205,382 · Radio 2 102,862 · Deezer
  59,558 · ABC 59,807); after `merge_radio` the table is **8,640,380** tracks
  (42 sources), each carrying the `mbid` its source resolved
- Fields include artist/title/album/year/MBID/ISRC/genres/genre_source

## Feature dataset

### `output/features/tracks.parquet`

- Producer: `dataset.build_features`
- Input: assembled tracks/transitions and the AB lowlevel table
- Output: **1,091,481 recordings** over 42 sources (KEXP 164,978 · WMBR
  101,668 · NTS 86,707 · WXYC 75,483 · BFFM 57,440 · KTUH 43,925 · thenorth
  41,118 · 6 Music 38,289 · KKUP 35,854 · KSDS 34,467 · … 42 sources in total),
  668 columns
- **One row per `(source, recording)`**, id = `<source>:<mbid>`. Ingest keys a
  track by its play id whenever KEXP had no `recording_id` at fetch time — 73%
  of plays, and essentially all of them before 2020 — so one recording was spread
  over many rows until MBID resolution gave it an identity. Those rows are
  indistinguishable to a ranker (same MBID means the same feature vector), so
  they are collapsed here: 1,440,440 play rows become 1,091,481 recordings.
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
  are dropped, so 26,642,426 assembled transitions become **2,318,026** — the
  radio sources run at 8.7 usable transitions per 100 assembled plays overall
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
  3.9% of training rows. A missing year never breaks the sequence: it is a
  metadata gap, not evidence about adjacency

| split | rows |
|---|---:|
| train | 1,624,446 |
| val | 464,106 |
| test | 229,474 |

## Rebuild

There are two entry points, because the first stage needs data that is not
shipped with the code.

**From the resolved source parquets** (the normal path):

```sh
uv run --project data python -m data.transitions.build.merge_radio         # radio sources + kept kexp/deezer -> output/
uv run --project data python -m data.transitions.build.fill_years
uv run --project data python -m data.transitions.build.build_features      # output/ -> output/features/
uv run --project data python -m data.transitions.build.context_features    # -> output/context/
```

Each source's build calls `sources.resolve.finalize`, so `plays.parquet`
already carries `mbid`; `resolve_mbids` (the old merge-stage join) is gone.
Release-aware disambiguation tables for ambiguous MusicBrainz keys are built
from the MB dump and current catalogue/source plays with
`uv run --project data python -m data.common.mb.disambiguate build`, optionally
applied in place with `... disambiguate apply` (with backups). When the derived
`key_resolution.parquet` exists, `sources.resolve` applies its candidate for
ambiguous keys and treats remix titles as exact/ISRC-only.
`merge_radio` drops the radio stations from the previous `output/tracks.parquet`
and rebuilds them from the per-source plays; KEXP is kept from the previous
assembled tables. A programming run breaks wherever `gap_next` is missing or
outside the station's window.

### `rebuild_features.sh`

The stages above are also wrapped in one script, in the order they must run:

```sh
./rebuild_features.sh
PYTHON=/path/to/python ./rebuild_features.sh
```

`fill_years` sits between `merge_radio` and `build_features`; skipping it costs
most of the catalogue its year, because the assembled table only carries
source-reported years. `build_features` peaks ~11 GB on the desktop (10 GB
DuckDB budget); the rest are small.

Fingerprint of the current build — compare after a rebuild:

| | |
|---|---:|
| catalogue (`output/features/tracks.parquet`) | 1,299,103 rows x 668 columns (527 `ll_`, 133 vectors) |
| catalogue rows with a year | 1,265,771 |
| feature transitions | 3,664,711 |
| context rows | 3,664,711 (train 2,567,166 / val 733,242 / test 364,303) |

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
- `uv run --project data python -m data.common.mb.disambiguate build` (then optional `apply`)
- `uv run --project data python -m data.common.ab.ab_lowlevel fetch`
- `uv run --project data python -m data.common.ab.flatten_lowlevel`

Dumps default to `~/spica-dumps`; override with `SPICA_DUMP_DIR`.
