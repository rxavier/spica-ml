---
license: mit
configs:
  - config_name: default
    data_files:
      - split: train
        path: context/train.parquet
      - split: validation
        path: context/val.parquet
      - split: test
        path: context/test.parquet
---

# spica

A next-track ranking dataset built from real radio and playlist sequences.

Each row is one position in a broadcast or playlist: the **context** — up to six
tracks that preceded it, with their metadata — and the **track that followed**.
The task it supports is: given what has been playing, which of these candidates
comes next.

Only the finished tables are published here. The source tables, the intermediate
joins and the build code are not included; how they were assembled is described
below.

## Files

- `context/train.parquet`, `context/val.parquet`, `context/test.parquet` — the
  context groups, split 70/20/10, ids and metadata only
- `features/tracks.parquet` — the catalogue: 796,937 recordings, 668 columns
  (metadata + 527 lowlevel dims + 133 vector means)
- The 133 vector dims are **inside `features/tracks.parquet`**. The full
  240-column vector file is a build input and is not published: it duplicated
  those 133 and the remaining columns (HPCP/THPCP, chords, key, contrast) are not
  used by the ranker.

## Joining the tables

`ctx_ids` and `pos_id` are catalogue `id`s, and features live only in the
catalogue. Join **indices**, not vectors: map each id to its catalogue row once,
then gather features per batch. Expanding the vectors inline would materialise
1.1M x 660 floats (~3 GB) for the train split alone.

```python
import polars as pl

BASE = "hf://datasets/rxavier/spica-transitions"
cat_ids = (
    pl.scan_parquet(f"{BASE}/features/tracks.parquet").select("id").with_row_index("pool")
)  # id -> catalogue row
train = pl.scan_parquet(f"{BASE}/context/train.parquet")

ctx_pool = (
    train.select(pl.int_range(pl.len()).alias("row"), "ctx_ids")
    .explode("ctx_ids")
    .join(cat_ids, left_on="ctx_ids", right_on="id", how="left")
    .group_by("row", maintain_order=True)
    .agg(pl.col("pool"))
)
pos_pool = train.select("pos_id").join(cat_ids, left_on="pos_id", right_on="id", how="left")
```

That is ~1 s and ~700 MB: 1,094,969 rows, 1,841,899 context slots, no unmatched
ids. `ctx_pool` is a list of up to six integer positions into the catalogue.

Read only the feature columns you need, once, and index it:

```python
features = [
    c
    for c in pl.scan_parquet(f"{BASE}/features/tracks.parquet").collect_schema().names()
    if c.startswith(("ll_", "mfcc_", "gfcc_", "barkbands_", "erbbands_", "melbands_"))
]
X = pl.read_parquet(f"{BASE}/features/tracks.parquet", columns=["id", *features])
# 796,937 x 660 float32: about 2.1 GB resident
```

Rows hold between 1 and 6 context tracks (`ctx_len`); pad or slice to a fixed
width before batching.

## Counts

| | rows |
|---|---:|
| train | 1,094,969 |
| validation | 312,632 |
| test | 154,336 |
| catalogue (`features/tracks.parquet`) | 796,937 |

By source, in the training rows: KEXP 315,327 · WXYC 75,966 · WMBR 72,461 ·
Spinitron WQSV 55,747 · ABC Double J 54,726 · ABC Triple J 50,892 · NTS 50,503 ·
BBC 6 Music 47,450 · Spinitron KUAA 39,409 · Spinitron KTUH 35,460. 28 sources
contribute in total.

## Columns

```text
source, sequence_id, split
ctx_ids, pos_id, ctx_len
ctx_artist, ctx_title, ctx_year, ctx_genres
pos_artist, pos_title, pos_year, pos_genres
```

- `ctx_ids` — list of up to 6 catalogue ids, oldest first
- `ctx_len` — how many of those slots are filled
- `ctx_artist`, `ctx_title`, `ctx_year`, `ctx_genres` and the `pos_*` fields
  match `ctx_ids` and `pos_id`
- `source` — `kexp`, `deezer`, `bbc6`, `bbc1`, `bbc2`, `wxyc`, `abc`,
  `abcdoublej`, `nts`, `wmbr`, `wfmu`, `wbgo`, `jazz24`, `kutx`, `wyep`, and one
  name per Spinitron station (`wqsv`, `wevl`, `kuaa`, `kbem`, `kcsm`, `kkup`,
  `kpoo`, `ksvr`, `ktuh`, `kuyi`, `kzum`, `wdcb`, `wzrd`)
- `ctx_ids` entries and `pos_id` are catalogue ids: `<source>:<mbid>`

**Feature vectors are not in the context rows.** They live once in
`features/tracks.parquet` and join by id, so a context row stays ids and
metadata and the same recording is not stored six times.

The catalogue has one row per recording. Besides the metadata fields
(`id`, `source`, `artist`, `title`, `album`, `year`, `mbid`, `genres`) it carries
**527 `ll_*` lowlevel dims** (the numeric descriptors from the AcousticBrainz
extraction) and **133 vector means** — `mfcc` 13, `gfcc` 13, `barkbands` 27,
`erbbands` 40, `melbands` 40 — which are the timbre/spectral envelope groups the
ranker reads as an optional block. There are no high-level classifier dims.

Every context and positive track has a non-empty artist and title. The year is
the earliest official MusicBrainz release year, or the year the source reported
for the release, and it is null for 3.0% of training rows (33,344 train, 9,690
validation, 4,846 test) — the stations that report no release metadata (WMBR,
WFMU, most Spinitron logs) and have no MusicBrainz year either. Genre is optional
and may be an empty list. There is no album field on the context rows.

**No negatives are materialised.** Mining them is the trainer's job; see below.

## How it was assembled

1. **Sequences.** KEXP play-by-play from its public API, Deezer editorial
   playlists, BBC Radio 1 / 2 / 6 Music programme tracklists (the ordered
   `segments.json` timeline, keeping only consecutive music segments within 120 s
   of each other), WXYC playlists, ABC Triple J and Double J plays, NTS shows
   (tracklists with the offset into the mix), WMBR and WFMU freeform show
   playlists, the NPR Cadence stations (WBGO, Jazz24, WYEP, KUTX) and 13
   Spinitron community stations. Consecutive plays are kept only within a
   session — a gap outside the source's window starts a new sequence, and where
   the source has no durations (WXYC, WMBR, Spinitron) the window applies to the
   interval between starts.
2. **Identity.** Each source track is resolved to a MusicBrainz recording:
   existing MBID first, ISRC, then exact normalised artist and title.
3. **Year.** The earliest official MusicBrainz release year for that recording.
   When MusicBrainz has none, the year the source reported for the release is
   used; when neither exists the field is null.
4. **Genres.** Top six tags, in precedence order: recording MBID → artist MBID →
   canonical artist name → alias name.
5. **Features.** AcousticBrainz lowlevel descriptors, 527 scalars, plus the 133
   vector means. Tracks without a lowlevel vector are dropped, which breaks
   sequences — the resulting runs are treated as sequences of their own.
6. **Recordings, not plays.** A play is one broadcast of a track; a recording is
   the track itself. KEXP only supplies a MusicBrainz recording id for part of
   its plays, so plays were keyed by their own id and resolved to a recording
   afterwards — one recording can end up spread over hundreds of rows. Those rows
   have identical features and cannot be told apart, so the catalogue keeps one
   row per recording: 1,103,318 play rows become 796,937 recordings. Transitions
   name recordings too, and back-to-back repeats of one recording are kept as
   self-transitions.
7. **Context.** One row per position: up to six preceding tracks and the positive
   next track. The context stops at the first track missing from the catalogue.
8. **Split.** `crc32("<source>|<sequence>") % 10` over whole sequences: `< 7`
   train, `< 9` validation, else test. No sequence straddles two splits.

One source was deliberately excluded:

- **89.3 The Current** — a tight rotation (28k distinct tracks over 800k plays,
  270 artists covering half of them). Including it cost 22% on KEXP and 42% on
  Deezer in evaluation, and its own rows mostly measure re-identification.

ListenBrainz was considered and not used, and the sources that were probed and
rejected — metal stations, classical, hip-hop/urban stations, BBC 1Xtra and the
Asian Network — are documented with their measured yield in the build repository.

## Using it

The candidate set is not part of the row. A common training setup is in-batch
negatives: score each context against every positive in the batch, so all
candidates are real next-tracks and no candidate-only prior (popularity,
typicality) helps. If you mine negatives yourself, note that an earlier revision
of this dataset shipped 15 per row drawn uniformly over distinct tracks, while
positives follow play frequency, and with the hard types taken as the *farthest*
tracks in feature space — both of which let a model rank by typicality without
consulting the context. Sampling negatives from the same distribution as the
positives, and excluding candidates that are recorded successors of the context's
last track, avoids that.

## Licence

MIT for this dataset. The features derive from AcousticBrainz (CC0 data) and
MusicBrainz (CC0); the source playlists and tracklists remain the property of their
stations, including NTS, and are included here as sequence metadata, not as audio.
