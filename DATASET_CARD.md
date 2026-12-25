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
- `features/tracks.parquet` — the catalogue: 1,590,639 source-recording rows
  (690,174 distinct MBIDs), 668 columns (metadata + 527 lowlevel dims + 133 vector means)
- The 133 vector dims are **inside `features/tracks.parquet`**. The full
  240-column vector file is a build input and is not published: it duplicated
  those 133 and the remaining columns (HPCP/THPCP, chords, key, contrast) are not
  used by the ranker.

## Joining the tables

`ctx_ids` and `pos_id` are catalogue `id`s, and features live only in the
catalogue. Join **indices**, not vectors: map each id to its catalogue row once,
then gather features per batch. Expanding the vectors inline would materialise
1.6M x 660 floats (~4.2 GB) for the train split alone.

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

That is ~1 s and ~1 GB: 2,952,038 rows, 5,266,691 context slots, no unmatched
ids. `ctx_pool` is a list of up to six integer positions into the catalogue.

Read only the feature columns you need, once, and index it:

```python
features = [
    c
    for c in pl.scan_parquet(f"{BASE}/features/tracks.parquet").collect_schema().names()
    if c.startswith(("ll_", "mfcc_", "gfcc_", "barkbands_", "erbbands_", "melbands_"))
]
X = pl.read_parquet(f"{BASE}/features/tracks.parquet", columns=["id", *features])
# 1,590,639 x 660 float32: about 4.2 GB resident
```

Rows hold between 1 and 6 context tracks (`ctx_len`); pad or slice to a fixed
width before batching.

## Counts

| | rows |
|---|---:|
| train | 2,952,038 |
| validation | 842,779 |
| test | 419,180 |
| catalogue (`features/tracks.parquet`) | 1,590,639 |

By source, in the training rows: KEXP 324,655 · WFMU 185,844 · SRF 3 171,835 ·
BBC 6 Music 151,016 · WUVT 128,857 · SRF Virus 126,567 · Spinitron WQSV
119,592 · ABC Double J 117,890 · WXYC 117,830 · SRF 1 113,530 · WMBR 112,794 ·
BBC 2 95,530. 46 sources contribute in total.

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
- `source` — `kexp`, `bbc6`, `bbc1`, `bbc2`, `wxyc`, `abc`,
  `abcdoublej`, `nts`, `wmbr`, `wfmu`, `ksds`, `wrek`, `wpfw`, `wslr`, `wuvt`,
  `echoes`, `hos`, `bffm`, the Swiss stations
  (`srf1`, `srf3`, `virus`), the Cadence stations (`wbgo`, `kutx`,
  `wyep`, `wrti`, `wemu`, `krcb`, `wwfm`, `ksut`, `weaa`, `kpr`, `wdet`,
  `thenorth`) and the Spinitron stations (`wqsv`, `wevl`, `kuaa`, `kbem`,
  `kcsm`, `kkup`, `kpoo`, `ksvr`, `ktuh`, `kuyi`, `kzum`, `wdcb`, `wzrd`)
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
the earliest official MusicBrainz release year, and it is null for **1.9% of
training rows** (55,529 train, 15,831 validation, 7,934 test) — recordings with
no MusicBrainz release year. Source-reported fallback years are not used.
Genre is optional and may be an empty list. There is no album field on the
context rows.

**No negatives are materialised.** Mining them is the trainer's job; see below.

## How it was assembled

1. **Sequences.** KEXP play-by-play from its public API, BBC Radio 1 / 2 / 6
   Music programme tracklists (the ordered `segments.json` timeline, keeping only
   consecutive music segments within 120 s of each other), WXYC playlists, ABC
   Triple J and Double J plays, NTS shows (tracklists with the offset into the
   mix; `Unknown Artist / Unknown Track` placeholders are dropped and break the
   run), WMBR and WFMU freeform show playlists (full 2000–2026 archive), KSDS
   jazz/blues, WREK freeform, WPFW and WSLR (Confessor community logs), WUVT
   college radio, Echoes and Hearts of Space programmes, BFFM, the Swiss
   public stations SRF 1, SRF 3 and SRF Virus, 12 NPR Cadence stations (WBGO,
   KUTX, WYEP, WRTI, WEMU, KRCB, WWFM, KSUT, WEAA, KPR, WDET, The North 103.3)
   and 13 Spinitron community stations. Consecutive plays are kept only within a
   session — a gap outside the source's window starts a new sequence, and where
   the source has no durations (WXYC, WMBR, Spinitron) the window applies to the
   interval between starts.
2. **Identity.** Each source's plays are resolved to MusicBrainz recordings as
   part of that source's build, over its distinct `(artist, title, isrc)` keys:
   a source-supplied MBID first (KEXP), then a unique ISRC, then the exact
   normalised artist and title. Ambiguous artist/title keys are disambiguated
   with MusicBrainz release data: source-album matches first, then number of
   official releases, earliest official release year, and MBID as tie-break.
   Remaining keys fall back through stripped-title and credited-artist passes,
   except that remix titles never strip/fold onto a base recording. The resolved
   `mbid` is stored on the play, and AcousticBrainz is fetched for new MBIDs
   immediately after.
3. **Year.** The earliest official MusicBrainz release year for that recording.
   Missing MusicBrainz years stay null; source-reported fallback years are not
   used.
4. **Genres.** Top six tags, in precedence order: recording MBID → artist MBID →
   canonical artist name → alias name.
5. **Features.** AcousticBrainz lowlevel descriptors, 527 scalars, plus the 133
   vector means. Missing MBIDs were backfilled from AcousticBrainz before the
   final build. Tracks without lowlevel features are dropped, which breaks
   sequences — the resulting runs are treated as sequences of their own. A track
   with features but no vector block is kept; the trainer zeroes the block.
6. **Recordings, not plays.** A play is one broadcast of a track; a catalogue row
   is one `(source, recording)` pair. KEXP only supplies a MusicBrainz recording
   id for part of its plays, so plays are resolved to a recording; one recording
   can end up spread over hundreds of plays. Those rows have identical features
   and cannot be told apart, so the catalogue keeps one row per `(source, mbid)`: 
   **1,590,639 rows** over **690,174 distinct MBIDs**. Transitions name
   recordings too, and back-to-back repeats of one recording are kept as
   self-transitions.
7. **Context.** One row per position: up to six preceding tracks and the positive
   next track. The context stops at the first track missing from the catalogue.
8. **Split.** `crc32("<source>|<sequence>") % 10` over whole sequences: `< 7`
   train, `< 9` validation, else test. No sequence straddles two splits.

Several sources were deliberately excluded:

- **89.3 The Current** — a tight rotation (28k distinct tracks over 800k plays,
  270 artists covering half of them). Including it cost 22% on KEXP and 42% on
  Deezer in evaluation, and its own rows mostly measure re-identification.
- **Deezer editorial playlists** — editorial ordering, not human/DJ sequencing.
- **Jazz24** — a single syndicated programme, not a human-sequenced show archive.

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
