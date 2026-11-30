# spica

Transition dataset for a local, CPU-only radio picker.

## Files

- `transitions.parquet` — one row per real transition, all sources.
  `source, sequence_id, position, prev_id, next_id, same_artist, split`
- `tracks.parquet` — one row per recording MBID: artist, title, album, year,
  bpm, key, key_scale, energy, the seven mood heads, danceability, timbre, and
  the instrumental head. `id` is unique and never null.
- `sources/` — raw inputs: KEXP plays, AcousticBrainz features, MusicBrainz
  tracklists and ISRC map, `corpus.sqlite`.
- `code/` — the builder.

## Sources

- **KEXP** (2020–2022): radio plays. A show segment is a sequence; consecutive
  tracks are a transition. Training 2020–2021, test 2022; a 5% show holdout is
  validation.
- **ListenBrainz playlists**: public, human-curated, MBID-native. Algorithmic
  playlists and bot imports were dropped; playlist order is the sequence.
- **Deezer editorial playlists**: editor-owned playlists across genres, moods
  and decades. Order is the sequence; tracks carry ISRC. Playlists are split
  80/10/10 by hash.
- **MusicBrainz**: not a main transition source. Its ISRC/recording map is used
  to resolve Deezer ISRCs; raw tracklists remain under `sources/` for provenance.
- **AcousticBrainz**: per-recording features. Low-level CSVs for bpm, key,
  danceability, onset, dynamics and loudness; high-level heads for moods,
  timbre, voice and energy.

## How they were joined

`recording MBID` is the only key. MusicBrainz and ListenBrainz are already MBID;
Deezer ISRCs were resolved through the MusicBrainz `isrc`/`recording` tables;
KEXP plays carry MBIDs. AcousticBrainz is joined by MBID. MusicBrainz tracklists
are **not** included in the main `transitions.parquet`.

`tracks.parquet` deduplicates by MBID and holds metadata plus the features Spica
can compute at inference: bpm, key, the ten heads (seven moods, danceability,
timbre, instrumental), and energy.

`energy` is Spica's 0–1 sequencing axis, computed from the heads:

```
(aggressive + party + danceability + (1 - acoustic) + (1 - relaxed)) / 5
```

It is not AcousticBrainz's separate energy head. The raw heads are also present,
so energy can be re-derived. The files deliberately do **not** hold EffNet
embeddings, Discogs styles, or AB-only extras.

`transitions.parquet` holds the edges. Within a `sequence_id`, positions are
consecutive and the chain is checked:

```
next_id[p] == prev_id[p+1]
```

Row order is never trusted; sequence order is encoded by `sequence_id` and
`position`.

## Limitations

- **AB coverage**: only ~22% of the MusicBrainz DJ-mix/mixtape MBIDs have AB
  features; many transitions are dropped by the builder. KEXP/Deezer/LB coverage
  is higher.
- **AB is frozen in mid-2022.** Post-2022 music is underrepresented.
- **MusicBrainz tracklists are excluded from the main dataset.** They are kept
  under `sources/` for provenance and the ISRC map, but are not transition rows
  and are not used for training or evaluation.
- **Metadata gaps**: year is often missing for corpus tracks; MB album was
  cleared to avoid leaking the mix title.
- **Only shared features.** No audio, no EffNet vector, no Discogs styles. A
  model trained here cannot use those at inference unless they are computed for
  external tracks.
- **Splits are time/playlist based**, not artist-disjoint, so the same track or
  artist can appear on both sides.
- **Mixed terms.** KEXP and Deezer terms restrict reuse; this is a private,
  non-commercial research corpus. MusicBrainz, ListenBrainz and AcousticBrainz
  are CC0.

## Builder

`code/build_context.py`:

1. reads `transitions.parquet` and `tracks.parquet`;
2. sorts by `(source, sequence_id, position)` and validates the chain;
3. for every position with at least N predecessors, takes the previous N tracks
   (`prev_id` at positions `i-N+1 … i`) and the positive `next_id` at `i`;
4. joins all of them to `tracks.parquet`; drops contexts with missing features;
5. samples negatives from the same source and split, different artist from the
   context and positive, not already in the context;
6. writes the context groups to `context/{train,val,test}.parquet`.

N is configurable (default 6). The emitted groups can be sliced to the last N
context tracks for variable-N training; resample negatives between epochs. This
is the intended augmentation: one Nmax=6 group supports N=1..6.

Tokenization is left to the consumer; the builder emits IDs and features, not
token arrays. Current build: 274,582 transitions, 133,909 tracks, and 31,185
groups at N=6 (train 22,199 / val 1,545 / test 7,441).

Run it with `python code/build_context.py --transitions transitions.parquet
--tracks tracks.parquet --out context --context 6`.
