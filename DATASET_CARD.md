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
tracks that preceded it, with their acoustic features and metadata — and the
**track that followed**. The task it supports is: given what has been playing,
which of these candidates comes next.

Only the finished tables are published here. The source tables, the intermediate
joins and the build code are not included; how they were assembled is described
below.

## Files

- `context/train.parquet`, `context/val.parquet`, `context/test.parquet` — the
  context groups, split 70/20/10
- `features/tracks.parquet` — the catalogue: 403,219 recordings, each with
  AcousticBrainz features at both levels (71 high-level, 527 lowlevel)
- `features/lowlevel_vectors.parquet` — 527,214 recordings keyed by `mbid`, with
  the *vector* and categorical low-level fields that the scalar flattening drops:
  HPCP/THPCP (36 each), chord histogram (24), MFCC/GFCC (13 each), barkbands (27),
  erbbands and melbands (40 each), spectral contrast (6), plus the key and scale
  strings. 240 columns, produced by `data.common.ab.lowlevel_vectors`. Only `mbid`
  joins it to the catalogue; the recording can appear under several sources.

## Counts

| | rows |
|---|---:|
| train | 599,485 |
| validation | 169,670 |
| test | 84,043 |
| catalogue (`features/tracks.parquet`) | 403,219 |

By source, in the training rows: KEXP 312,760 · WXYC 75,405 · ABC Triple J
50,254 · NTS 50,251 · BBC 6 Music 46,572 · Radio 1 32,801 · Radio 2 20,339 ·
Deezer 11,103.

## Columns

```text
source, sequence_id, split
ctx, pos
ctx_ids, pos_id, ctx_len
ctx_artist, ctx_title, ctx_year, ctx_genres
pos_artist, pos_title, pos_year, pos_genres
```

- `ctx` — list of up to 6 × 71 floats, oldest first
- `pos` — 71 floats
- `ctx_ids`, `ctx_len`, and the metadata lists match `ctx`
- `source` — `kexp`, `deezer`, `bbc6`, `bbc1`, `bbc2`, `bbc1xtra`, `bbcasian`,
  `wxyc`, `abc`, `nts`, `wmbr`
- `ctx_ids` entries and `pos_id` are catalogue ids: `<source>:<mbid>`

The catalogue has one row per recording. Besides the same metadata fields
(`id`, `source`, `artist`, `title`, `album`, `year`, `mbid`, `genres`) it
carries **71 `hl_*` high-level dims** (18 Essentia classifiers) and **527
`ll_*` lowlevel dims** (the numeric descriptors from the same AcousticBrainz
extraction). Both levels join to the context rows by id.

Every context and positive track has a non-empty artist and title, all 71
high-level dims, and a year: the earliest official MusicBrainz release year, or
the year the source reported for the release. `pos_year` and `ctx_year` are 0
only if both are missing, which does not happen in this build. Genres are
optional and may be an empty list. There is no album field on the context rows.

**No negatives are materialised.** Mining them is the trainer's job; see below.

## How it was assembled

1. **Sequences.** KEXP play-by-play from its public API, Deezer editorial
   playlists, BBC Radio 1 / 2 / 6 Music / 1Xtra / Asian Network programme
   tracklists (the ordered `segments.json` timeline, keeping only consecutive
   music segments within 120 s of each other), WXYC playlists, ABC Triple J
   plays, NTS shows (1,833 shows, 76,048 episodes, tracklists with the offset
   into the mix), and WMBR freeform playlists (TrackBlaster, 1984 onward, with
   per-play timestamps from about 2000). Consecutive plays are kept only within
   a session — a gap outside the source's window starts a new sequence.
2. **Identity.** Each source track is resolved to a MusicBrainz recording:
   existing MBID first, then release-group plus title, then exact normalised
   artist and title.
3. **Year.** The earliest official MusicBrainz release year for that recording.
   When MusicBrainz has none, the year the source reported for the release is
   used; when neither exists the field is null.
4. **Genres.** Top six tags, in precedence order: recording MBID → artist MBID →
   canonical artist name → alias name.
5. **Features.** AcousticBrainz vectors at both levels: 71 high-level
   dimensions across 18 Essentia classifiers, and 527 lowlevel numeric
   descriptors. Tracks without high-level features are dropped, which breaks
   sequences — the resulting runs are treated as sequences of their own.
6. **Recordings, not plays.** A play is one broadcast of a track; a recording is
   the track itself. KEXP only supplies a MusicBrainz recording id for about a
   quarter of its plays (almost none before 2020), so plays were keyed by their
   own id and only resolved to a recording afterwards — one recording can end up
   spread over hundreds of rows. Those rows have identical features and cannot be
   told apart, so the catalogue keeps one row per recording: 706,878 play rows
   become 403,219 recordings. Transitions name recordings too, and back-to-back
   repeats of one recording are kept as self-transitions.
7. **Context.** One row per position: up to six preceding tracks and the positive
   next track. The context stops at the first track missing from the catalogue.
8. **Split.** `crc32("<source>|<sequence>") % 10` over whole sequences: `< 7`
   train, `< 9` validation, else test. No sequence straddles two splits.

One source was deliberately excluded:

- **89.3 The Current** — a tight rotation (28k distinct tracks over 800k plays,
  270 artists covering half of them). Including it cost 22% on KEXP and 42% on
  Deezer in evaluation, and its own rows mostly measure re-identification.

ListenBrainz and WFMU were also considered but not used.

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
