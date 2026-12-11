# Bulk dumps of ordered listening / playlist data

Candidate sources for the Spica transition dataset, theme: **public bulk datasets
and dumps of ordered listening or playlist data** (genre-agnostic, but filterable
into metal / classical / prog / jazz via tags or metadata).

Every entry below was checked against a live URL on **2026-12-10**; sizes, file
names and schemas in the "verified" lines are copied from actual `curl` responses
or from files downloaded and opened, not from memory. Candidates already used by
the pipeline (KEXP, Deezer editorial, BBC, WXYC, ABC Triple J, NTS) are out of
scope and not evaluated.

## What a candidate has to provide

The pipeline needs, in this order of importance:

1. **Per-user or per-curator order with timestamps**, so adjacency can be cut at
   a gap threshold. A dump of unordered co-occurrence or of play counts is not a
   sequence source.
2. **An identity path to a MusicBrainz recording** — MBID directly, ISRC, or
   artist+title strings resolvable against the MB recording table.
3. **Enough catalogue breadth** to filter into under-represented genres, and
   metadata (`genre`, `tag`, album) that supports that filter.
4. A licence that allows the derived sequence metadata to be published, or at
   least used internally without poisoning the public dataset.

The distinction that decides usability is (3) in the brief: **adjacency a human
chose** (a DJ's next track, a curator's next playlist entry, a listener's next
scrobble) versus **adjacency an algorithm produced** (autoplay, personalisation
feed, recommender-served track). Several otherwise excellent dumps are
algorithmic or mixed and say so explicitly.

## Ranking

| # | source | sequences | timestamps | identity | licence | verdict |
|---|---|---|---|---|---|---|
| 1 | **ListenBrainz** (listens + metadata) | per-user, arbitrary gaps | yes, 1 s | **MBID native** (~97% in a sampled shard) | **CC0** | **strong** |
| 2 | **#nowplaying** (Zenodo 2594483) | per-user tweets | yes, 1 s | **MBID per event** | **CC-BY-4.0** | **strong** |
| 3 | **Music4All-Onion** (Zenodo 6609677) | per-user | yes, 1 s | artist/title after a companion file; Spotify ids | CC-BY-4.0 | worth a look |
| 4 | **MLHD+** (MetaBrainz FTP) | per-user, whole history | yes, 1 s | **MBID native** | none stated; upstream Last.fm non-commercial | worth a look (licence) |
| 5 | **Spotify MPD** (mirror) | playlist order | no | artist/title + Spotify URI | research-only, **no redistribution** | worth a look (research only) |
| 6 | **Deezer listening events 2024** | sessions (`session_id`) | yes, 1 s | **anonymous ints** | CC-BY-NC-4.0 | reject — no identity |
| 7 | **Yambda-5B** | per-user | relative, 5 s bins | **anonymous ints** | Apache-2.0 label, "research only" text | reject — no identity |
| 8 | **Melon Playlist Dataset** | playlist order | no | artist/title, genre | research; access dead since 2024 | reject — access |
| 9 | **KKBox / WSDM 2018** | none (no order) | **no** | ISRC in a side file | competition rules | reject — no sequence |
| 10 | **Spotify MSSD / skip-prediction** | sessions | yes | **hashed track ids** | research, host dead | reject |
| 11 | **LFM-1b / LFM-2b / 30Music** | per-user | yes | none (strings) | **withdrawn upstream** | reject — unavailable |
| 12 | **AotM-2011, MSD Taste Profile, MTG-Jamendo, AcousticBrainz** | — | — | — | — | reject — no usable sequence |

---

## 1. ListenBrainz — listens dumps (**strong**)

**What it is.** ListenBrainz (MetaBrainz) publishes full and daily-incremental
dumps of every listen its users submit. A listen is `(user, timestamp, recording)`;
the public dump resolves most recordings to MusicBrainz IDs and carries artist,
release and artist-credit MBIDs alongside.

**URLs**

- docs: <https://listenbrainz.readthedocs.io/en/latest/users/listenbrainz-dumps.html>
- data page: <https://listenbrainz.org/data-dumps/>
- actual files: <https://data.metabrainz.org/pub/musicbrainz/listenbrainz/>
  (`fullexport/`, `incremental/`, `spark/`, `sample/`, `mlhd/`)

**Access**

- Full dump (2026-11-15, id 2789):
  `listenbrainz-listens-dump-2789-20261115-000003-full.tar.zst` — **246 GB**,
  JSONL, one `.listens` file per listen-month under `listens/YYYY/MM.listens`.
- Same cycle: `listenbrainz-spark-dump-…-full.tar` — **245 GB**, a tar of Parquet
  shards grouped by user (`0.parquet`, `1.parquet`, …). The docs describe these as
  Zstandard-compressed Parquet, but the 2026-11-15 archive is plain `PAR1` (verified
  by extracting a member and reading it directly), so no external zstd pass is needed.
- `listenbrainz-statistics-dump-…tar.zst` — 23 GB (aggregates, not needed).
- Daily incrementals: e.g. `…-2831-20261206-…-incremental.tar.zst` — **878 MB/day**.
- Public "sample" archive (`listenbrainz-sample-dump-20250610-094311.tar.zst`,
  **235 MB**) contains the metadata caches, popularity tables and the tag/genre
  Parquet files — useful to prototype the join without the 246 GB.
- No registration, no agreement, plain HTTP + `.md5`/`.sha256` per file. Retention
  is two full dumps (~1 month), so pin a dump id or mirror it.

**Verified schema** (read from `0.parquet` of the 2026-11-15 spark dump, 1 103
rows / 4 users):

```text
listened_at TIMESTAMP, created TIMESTAMP, user_id BIGINT,
recording_msid VARCHAR, artist_name VARCHAR, artist_credit_id BIGINT,
release_name VARCHAR, release_mbid VARCHAR, recording_name VARCHAR,
recording_mbid VARCHAR, artist_credit_mbids VARCHAR[]
```

Sample row (trimmed):

```text
(2002-10-01 00:00:01, 2026-06-29 08:15:30.385, 138674, '4d9cd780-…',
 'Crowded House', 2110, 'Temple of Low Men', '9855be31-…',
 'Into Temptation', 'aa3a7365-044e-4fd4-bc11-f7b93aa75047', ['9854d99f-…'])
```

The JSONL variant is the same information plus the *user name* in clear:

```json
{"user_id":138674,"user_name":"lioshizic","timestamp":1033430401,
 "track_metadata":{"track_name":"Winning Numbers","artist_name":"The Mutton Birds","additional_info":{}},
 "recording_msid":"47415190-d86b-44fc-828c-ced2b69d81fe"}
```

**Sequence semantics.** This is the closest thing to "what a human chose next"
at listener scale: one person's own playback order, with a submission timestamp.
Timestamps are at second granularity (the Parquet type is a timestamp; values in
the sampled shard are whole seconds). Sessions must be inferred by gap, exactly
as the pipeline already does for radio; `recording_length` is available in the
dump's metadata shards if a tight gap bound is wanted.

Caveats:

- Some users imported whole libraries, which lands as a block of listens sharing
  one timestamp (the sampled shard is entirely `2002-10-01 00:00:01`; 1 103 rows
  across 4 users). Those produce zero-gap "sequences" that are not real
  adjacency — they must be filtered (e.g. drop runs where >N consecutive rows
  share a timestamp, or where gap variance is 0).
- A user's listens include auto-play/streaming-backend submits. The dump gives no
  `is_organic` style flag, and `additional_info` (which sometimes carries
  `submission_client`, `music_service`) is **dropped** in the spark dump. Treat
  sessions as "listener-observed order", not as deliberate curation.
- Deleted listens are only reflected by re-importing a fresh *full* dump —
  incrementals never contain deletions.

**Metadata.** artist name, recording name, release name, release MBID, artist
credit MBIDs, recording MBID. No ISRC in the listens dump. Genre/tags are not in
the listens dump but ship alongside it, verified in the sample archive:

```text
lbdump/spark/recording_tag.parquet          lbdump/spark/artist_tag.parquet
lbdump/spark/recording_genre.parquet        lbdump/spark/artist_genre.parquet
lbdump/spark/release_group_genre.parquet    lbdump/spark/release_group_tag.parquet
lbdump/spark/recording_length.parquet       lbdump/spark/release_group_metadata.parquet
```

So the genre filter is a join on `recording_mbid` → `recording_genre`/`recording_tag`
(MusicBrainz tags, the same vocabulary the pipeline already uses in
`recording_genres_full.parquet`). Metal/classical/prog/jazz presence is then a
`WHERE genre IN (…)` over MBIDs, no string matching. `recording_tag` also carries
the vote counts.

**Coverage.** ~2.5 billion listens as of Aug 2026 — MetaBrainz's own status post:
"we went from 0 to 1 billion listens in 7 years – then to 2.5 billion in the next
one and a half years" (<https://blog.metabrainz.org/2026/08/19/growing-pains-an-update-on-the-listenbrainz-service-status/>);
release notes in Sep 2026 cite ~2.7 billion. History reaches back to 2002
(imported Last.fm histories), with the bulk in 2015-2026. The user base skews
toward self-hosted/Navidrome/Plex and rock/metal/electronic listeners, which is
favourable for the under-represented genres the brief cares about.

**Licence.** The dump ships `COPYING` = **CC0 1.0 Universal** (verified: the file
in the sample and full archives is the CC0 text). ListenBrainz's footer states
"User listen data and text is made public under the CC0 license". This is the
only candidate here whose licence permits redistributing derived sequence
metadata without argument. Practical caveat: the JSONL dump contains
`user_name`, so any derived table must drop user identifiers regardless of CC0
(and the numeric `user_id` is a stable pseudonym, so it must not be published
either).

**Ingestion effort.**

- Volume: 246 GB compressed / roughly 1.2 TB as JSONL. The server's `/media`
  volume has ~0.7 TB free, so do **not** land the whole thing; stream it.
- The Parquet tar is the better target: one member per user group, ~900 members.
  Because it is a tar over HTTP with `accept-ranges: bytes`, a reader can fetch
  the 512-byte header of each member, skip the payload with a range request, and
  pull only the shards it wants. Sampling ~50 of ~900 shards gives a few hundred
  thousand users without the 245 GB.
- If only recent years matter, remember the members are ordered by user, not by
  date, so a shard mixes years; the JSONL archive is ordered by year/month
  (`listens/2002/10.listens`, …) but is a single 246 GB stream, so reaching 2026
  means streaming almost all of it.
- Identity burden: near zero (~97% of rows carry `recording_mbid`; the sampled
  shard had 1 074/1 103). The remainder has `recording_msid` + names and can go
  through the existing artist/title resolver.
- Suggested sampling: 20-50 k users, all-time, then keep sessions with
  >= 2 tracks and gaps <= the pipeline's window; cap per-user contribution so a
  few power users do not dominate.

**Verdict: strong.** It is the only source that is simultaneously (a) genuinely
per-listener ordered, (b) MBID-native, (c) CC0, and (d) large enough to matter.
The dataset card's "considered but not used" line is out of date: with the 2026
dumps there is no technical blocker, only the ingestion cost of a 246 GB stream
and the import-artifact filtering above.

**Playlists.** ListenBrainz also hosts user-created playlists (JSPF, ordered,
public), but there is **no bulk playlist dump in the current export**: the FTP
`fullexport/` for 2026-11-01 and 2026-11-15 contains only `-full` (listens,
spark, statistics) directories, and the maintainer docs say the `-db` job that
produces the public Postgres dump has been failing with the database size (the
same "growing pains" post). Playlists today would have to be harvested per user
through the public API, which makes them a secondary, API-sourced corpus rather
than a dump.

---

## 2. #nowplaying — 126 M timestamped listening events with MBIDs (**strong**)

**What it is.** A dump of Twitter `#nowplaying` / `#listento` / `#listeningto`
tweets: users publicly posting what they were listening to. Zangerle et al.
(Zenodo, 2019) publish the full collection with a MusicBrainz recording ID per
event.

**URL.** <https://zenodo.org/records/2594483> ·
`https://zenodo.org/records/2594483/files/nowplaying_dataset.tar.gz?download=1`

**Access.** One file, **39 434 104 281 bytes (39.4 GB)** gzip tar, open download,
no registration. Verified with `curl -I` (HTTP 200, that exact content-length).

**Contents** (verified by range-downloading the first 40 MB and decompressing):

```text
full_dataset/2012.csv          # one CSV per year; 2012.csv alone is 22 GB raw
'cc8b646c…','twicca','2012-05-01 09:50:58','Black Swan','TAK','9f4aeda9-41f3-46d5-be31-4499c7d99db5'
'8822bdc7…','TweetDeck','2012-02-08 08:14:08','Make It Real','The Jets','363a9d1e-…'
'8822bdc7…','TweetDeck','2012-02-08 08:14:08','Make It Real','The Jets','ce49f5b2-…'
```

Columns: **user hash, tweet source, timestamp (second), track title, artist
name, MusicBrainz recording MBID**. Some events list several MBIDs (the resolver
offered multiple candidates for one tweet) — those need a de-duplication rule,
not a join failure.

**Sequence semantics.** Per-user order by tweet time. Adjacency is "the next
track this person bothered to tweet", which is human but *sparse and
self-selected*: a user tweets a fraction of what they play, so a gap of 4 s may
be a real consecutive listen and a gap of 40 min may hide twenty unlisted
tracks. The same gap-window discipline as the radio sources applies, but the
window should be tighter and the yield is much lower per user. This is a "real
human next choice" source, not an algorithmic one.

**Metadata.** artist name, track title, MBID, source client, timestamp. No
album, no ISRC, no genre in the dump. Genre comes from the MBID → MB tags, same
as ListenBrainz.

**Coverage.** 126 million events. Years are split one CSV per year (2012 is the
first visible in the sample and alone is 22 GB uncompressed). Genre skew is
mainstream pop/rock with a long tail; the MBID join means metal/jazz/prog
listeners who did tweet are recoverable, but per-genre volume will be thin
compared with ListenBrainz.

**Licence.** **CC-BY-4.0** (verified via the Zenodo API `metadata.license.id`).
Attribution + citation of Zangerle et al., ISM 2014 required. No non-commercial
or no-redistribution clause — this is the most permissive *and* smallest-footprint
of the "real listening" dumps. (Twitter's own ToS on the underlying tweets is a
theoretical overlay; the dataset has been redistributed by Zenodo since 2019
without issue. Derivative sequence metadata, not tweets, is what the pipeline
would publish.)

**Ingestion effort.** 39.4 GB compressed, one pass, ~126 M rows, plain CSV.
Identity is already an MBID for the majority; the multi-MBID rows and rows with
empty MBID go to the artist/title resolver. Genre filter after the MB join.
Main work is sessionisation: dedupe repeated identical (user, ts, recording)
rows, drop users with < 3 events, and apply a gap cutoff (I would start at
~10 min rather than the radio 120 s, because tweets are not plays).

**Verdict: strong.** Second only to ListenBrainz, and much cheaper to try: one
40 GB download, no licence negotiation, MBID-native. Its weakness is density
(tweet-driven, not playback-driven) and the absence of album/duration, not
licensing or identity.

---

## 3. Music4All-Onion — 253 M timestamped listening events over a 56 k-track catalogue (**worth a look**)

**What it is.** The CIKM 2022 extension of Music4All: 26 audio/video/metadata
feature sets for 109 269 tracks plus **252 984 396 Last.fm listening records of
119 140 users**.

**URL.** <https://zenodo.org/records/6609677> ·
`…/files/userid_trackid_timestamp.tsv.bz2` (2.2 GB)

**Access.** Zenodo, open, no registration, individual files downloadable
(verified: range request on the 2.2 GB `.bz2` returned HTTP 206; 30 MB decoded
to 3.1 M rows).

**Verified schema** (first rows of the decoded stream):

```text
user_id	track_id	timestamp
51549	iJTBIGHPjgJcT4Bt	2013-01-27 21:42:38
51549	iJTBIGHPjgJcT4Bt	2013-01-27 21:38:53
```

`track_id` is a 16-character alphanumeric Music4All id, not a playlist title;
timestamps are second granularity and appear **descending** within a user block.
The companion `userid_trackid_count.tsv.bz2` (550 MB) has per user-track counts.

**Sequence semantics.** Real per-user Last.fm scrobbles — same family as
LFM-1b/2b, human listening with real gaps. The sampled user is on repeat
(≈3 min 45 s between identical rows) which is fine for sessionisation but shows
why durations matter.

**Metadata and the identity catch.** The listening file carries **only a
numeric user id and a 16-char track id**. Artist/title live in Music4All's own
`id_information.csv` (`artist`, `song`, `album`) and `id_metadata.csv` (Spotify
attributes incl. Spotify id), distributed separately by the authors
(`contact4Music4All@gmail.com`, Google Drive; the Onion files themselves do not
include them). Genres and tags for the same ids are in Onion:
`id_genres_tf-idf.tsv.bz2`, `id_tags_dict.tsv.bz2`, plus Essentia/OpenSMILE
features for the same 109 269 tracks. So the plan works only as a two-part
download: Onion events + Music4All metadata CSVs.

**Coverage.** 119 140 users, 56 512 tracks in the listening file, 2013-era
histories (the sample is Jan 2013), Last.fm population. Catalogue is only 56 k
tracks — convenient for identity work and acoustic features, but narrow in genre
breadth: it is "popular tracks that survived matching", so extreme metal or
contemporary classical will be thin.

**Licence.** Zenodo record says **CC-BY-4.0**. Provenance is Last.fm scrobbles
(via the Music4All lineage), and Last.fm's own terms are the reason LFM-1b/2b
were withdrawn; the CC-BY label is what the authors assert, and it has stood
since 2022. Flag for a legal read before publishing derived rows.

**Ingestion effort.** 2.2 GB + 550 MB compressed, ~253 M rows, straightforward
TSV. Identity: 56 k tracks, one-off artist/title resolution, trivial. Sampling:
take users with enough events in a window; watch the descending sort.

**Verdict: worth a look.** Excellent sequence density and licence, but the
identity chain depends on a second, request-only metadata release, and a 56 k
catalogue limits how much metal/classical it can contribute.

---

## 4. MLHD+ — the cleaned Music Listening Histories Dataset (**worth a look, licence-gated**)

**What it is.** MetaBrainz's cleaned re-release of McGill's MLHD: Last.fm
listening histories with canonical MusicBrainz MBIDs, one file per user, plus a
`-partial` set for rows that could not be fully resolved.

**URL.** <https://data.metabrainz.org/pub/musicbrainz/listenbrainz/mlhd/> ·
wiki: <https://musicbrainz.org/doc/MLHD+>

**Access.** 16 `mlhdplus-complete-<0..f>.tar` files (verified HEAD:
`content-length: 16365660160`, i.e. **15.2 GiB each**, ~16.4 GB decimal, total
~262 GB) and 16 `mlhdplus-partial-*.tar` (~2 GB each). No registration,
`md5sums` published.

**Format** (verified by range-reading the head of `mlhdplus-complete-0.tar`):

```text
00/004927e0-092d-4eea-b928-eea7a8ca3b48.txt.zst     (347 049 bytes)
```

Each user file is zstd-compressed, tab-separated, no header:
`timestamp \t artist-MBIDs (comma-separated) \t release-MBID \t recording-MBID`.
Unix epoch seconds. 256 directories of UUID-named user files. `-partial` holds
rows with missing MBIDs, raw values left as-is.

**Sequence semantics.** Whole scrobble histories per user, real listening order
and real gaps, 2002-2014 Last.fm era. This is the cleanest "per-user session"
data of the Last.fm family, and unlike LFM-1b/2b it is *still downloadable* and
already resolved to MBIDs (canonical recordings, redirects followed — the MLHD+
fixes are exactly the duplicate/conflation problems of the original).

**Metadata.** timestamp + recording/artist/release MBIDs. No track title, no
album name, no genre in the file — titles and tags come from the MB dump the
pipeline already has. Genre filter is therefore free and exact.

**Coverage.** ~27 k users, 2002-2014, Last.fm (rock/metal/electronic skew, very
good for the target genres). The distribution is 576 ~1 GB units in the original
MLHD; MLHD+ keeps one file per user and the same corpus.

**Licence.** **No licence file is shipped** in the MLHD+ archives, and the wiki
page documents structure but not terms. The upstream MLHD page states the data
comes from Last.fm users who "agreed to make their data available for
non-commercial use" and calls for citation
(<https://ddmal.ca/research/The_Music_Listening_Histories_Dataset_(MLHD)/>).
Treat MLHD+ as **research / non-commercial, not redistributable**. This rules
out publishing derived context rows from it, but does not rule out using it to
build a teacher graph or for internal evaluation, subject to a decision by you.

**Ingestion effort.** 262 GB compressed total, but you can pull a subset: one
tar is 15 GB for roughly 1/16 of the users (~1.7 k users), and the files are per
user so partial extraction is natural. Identity: MBID, zero work. The one
warning is that the MLHD timestamps are also polluted by bulk imports in some
histories; the `-partial` split partly surfaces this.

**Verdict: worth a look.** Technically the best Last.fm-derived option left
since LFM-1b/2b were pulled, and MBID-native; the blocker is licensing
(non-commercial, no redistribution), so it is an internal-teacher/eval source,
not a publishable one.

---

## 5. Spotify Million Playlist Dataset (**worth a look, research-only**)

**What it is.** The RecSys Challenge 2018 corpus: 1 000 000 user-curated
playlists, 66.3 M track occurrences, ~2.2 M unique tracks, ~296 k artists,
created 2010-2017, released as 1 000 JSON slices.

**URLs.** Official: <https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge>
— **the page now says "The dataset associated with this challenge is not
available for download anymore. We request you to directly reach out to Spotify
Research for access to this dataset."** Widely mirrored, e.g.
<https://huggingface.co/datasets/jaxliu/Spotify_Million_Playlist_Dataset_Challenge>
(verified: ~1 000 × ~34 MB `data/mpd.slice.*.json`, ≈34 GB total).

**Verified schema** (range-read of `mpd.slice.0-999.json`):

```json
{"info": {"generated_on": "2017-12-03 08:41:42", "slice": "0-999", "version": "v1"},
 "playlists": [{"name": "Throwbacks", "collaborative": "false", "pid": 0,
   "modified_at": 1493424000, "num_tracks": 52, "num_albums": 47, "num_followers": 1,
   "tracks": [{"pos": 0, "artist_name": "Missy Elliott",
     "track_uri": "spotify:track:0UaMYEvWZi0ZqiDOoHU3YI",
     "artist_uri": "spotify:artist:2wIVse2owClT7go1WT98tk",
     "track_name": "Lose Control (feat. Ciara & Fat Man Scoop)",
     "album_uri": "spotify:album:6vV5UrXcfyQD1wu4Qo2I9K",
     "duration_ms": 226863, "album_name": "The Cookbook"}]}]}
```

**Sequence semantics.** Playlist order, with an explicit `pos`. This is
curator-chosen adjacency — genuinely "what a human put next" — but there is **no
per-track timestamp**, only a playlist-level `modified_at`. So the time-gap
filter cannot be applied; a playlist is one sequence and its internal order is
the only signal. Some playlists are algorithmic or imported, and the MPD README
warns the sample is non-uniform. No way to tell human from algorithmic at row
level.

**Metadata.** artist/track/album names + Spotify URIs + duration, playlist name,
num_followers. No genre; genre requires MB tags after resolution.

**Identity.** Two routes:

- Spotify `track_uri` → MusicBrainz via the URL relationships in the MB dump
  (`l_recording_url` → `url` where `url` is `open.spotify.com/track/…`). No rate
  limits, but MB coverage of Spotify track ids is partial and skewed to popular
  tracks.
- Spotify API `/v1/tracks?ids=` (50 per call, ~2.2 M ids → ~44 k calls; with
  client-credentials and ~10 req/s that is ~1-2 h) to get ISRCs, then the
  existing ISRC resolver. Needs a Spotify developer app; the MPD URIs are old
  and a share are dead/relinked.

**Coverage.** 2010-2017, global Spotify users, pop/rock/hip-hop heavy. Metal and
classical are present but a small slice; playlist titles give a weak genre hint.

**Licence.** Quoted from the challenge rules page: *"The dataset and challenge
are available strictly for research and non-commercial use. You may not
redistribute or make available any part or whole of this dataset."* That is a
hard no for publishing derived playlist rows, and it is the reason I would not
build on it without a written answer from Spotify Research. The HF mirror does
not change the terms.

**Ingestion effort.** 34 GB JSON, ~66 M track rows, zero timestamps. Identity
resolution is the dominant cost (~2.2 M tracks through MB URL rels and/or the
Spotify API). Sampling: a few hundred slices is enough for a first look.

**Verdict: worth a look only as a research/eval corpus**, not as a publishable
source. Technically easy, legally constrained, and it adds playlist-order
adjacency which the pipeline already has from Deezer editorial playlists — with
less metadata (no ISRC, no MBID) and no timestamps.

---

## 6. Deezer listening events dataset (2024) — **reject (no identity)**

**What it is.** 700 M timestamped listening events from 3.4 M anonymised Deezer
users, March-August 2022, 50 k anonymised songs, with precomputed embeddings;
released with the RecSys 2024 paper "Transformers Meet ACT-R".

**URL.** <https://zenodo.org/records/13890194> (`recsys24_deezer_dataset.tar.gz`,
**7.8 GB**).

**Verified schema** (range-downloaded, extracted one session shard, read with
DuckDB):

```text
user_id BIGINT, track_id BIGINT, session_id BIGINT, ts BIGINT
(2221415, 18127, 559, 1658376527)
(1296562, 36071, 374, 1654085603)
```

**Sequence semantics.** Excellent for sequential recommendation: explicit
`session_id` and epoch-second `ts`, 3.4 M users, 700 M events. This is real
playback, not playlists.

**Why reject.** `track_id` is an anonymous integer; the archive's only other
content is `user_sessions/` plus (per the record) embedding vectors for the same
anonymised ids. There is **no artist/title/ISRC/MBID mapping**, so the events
cannot be joined to the catalogue or to AcousticBrainz. It is a perfect
ID-based benchmark and useless for this pipeline.

**Licence.** CC-BY-NC-4.0 (verified via Zenodo API).

---

## 7. Yambda-5B (Yandex Music) — **reject (no identity)**

**What it is.** 4.79 B interactions (4.65 B listens) from 1 M users over 9.39 M
tracks, with likes/dislikes and an organic-vs-recommendation flag; 2024-2025.

**URL.** <https://huggingface.co/datasets/yandex/yambda> ·
preprint <https://arxiv.org/abs/2505.22238>.

**Access/size** (verified via HF API tree): `flat/5b/listens.parquet` **36.7 GB**,
`flat/500m/listens.parquet` 3.7 GB, `flat/50m` 369 MB; `sequential/*` variants
(per-user lists) 42.5 GB at 5B. Public, no gate.

**Schema.** `uid, item_id, timestamp, is_organic, played_ratio_pct,
track_length_seconds`; the sequential files hold `item_ids[]` + `timestamps[]`
per user. Timestamps are **relative deltas binned to 5 s**, not wall clock — so
no year/era features and no absolute session date.

**Why reject.** `item_id` is a Yandex Music integer. The shipped
`artist_item_mapping.parquet` and `album_item_mapping.parquet` are *id → id only*
(verified: columns `artist_id UINTEGER, item_id UINTEGER`, 9 271 906 rows). There
is no name table, so no MBID/ISRC resolution without scraping the Yandex
catalogue. `is_organic` is a genuinely valuable signal (the only dump here that
labels algorithmic vs organic) but it does not help when the items are opaque.

Also note the licence tension: the card is tagged Apache-2.0 while the text says
"published exclusively for scientific and research purposes".

---

## 8. Melon Playlist Dataset — **reject (access dead, no timestamps)**

148 826 playlists (115 071 train), 649 091 songs with Korean genre/sub-genre,
playlist tags, mel-spectrograms; Kakao/MTG, ICASSP 2021. Ordered `songs` per
playlist, no per-track timestamps. Access was via Kakao Arena, which the MTG
README says has been unavailable since 2024-02-12 ("Contact us for further
details to access the dataset"), so it is effectively request-only and broken.
Even if obtained: Korean-language catalogue, no MBID/ISRC, genre taxonomy not
aligned with MB, competition-style terms.

## 9. KKBox / WSDM Cup 2018 — **reject (no sequence)**

Not a sequence dataset: `train.csv` is `msno, song_id, source_system_tab,
source_screen_name, source_type, target` with **no timestamp and no order**;
`songs.csv` has `genre_ids`, `artist_name`, `song_name`, `language`, and
`song_extra_info.csv` carries **ISRC** (a good identity bridge), but with no
adjacency there is nothing to build transitions from. Kaggle account + rules
acceptance required, redistribution prohibited.

## 10. Spotify Music Streaming Sessions Dataset / Sequential Skip Prediction — **reject**

160 M listening sessions, 3.7 M tracks with audio features (MSSD, WWW 2019);
sessions with skip events. But the track identifiers are hashed/anonymised with
no artist/title mapping, and the hosting (CrowdAI, then the AIcrowd skip
challenge) is dead: `crowdai.org` no longer resolves. Same identity wall as
Deezer 2024 with a worse download story.

## 11. Last.fm family: LFM-1b, LFM-2b, 30Music — **reject (withdrawn)**

Both JKU pages now say the same thing, verbatim: *"The dataset is not available
for download anymore due to license issues."*
(<http://www.cp.jku.at/datasets/LFM-2b/>, <http://www.cp.jku.at/datasets/LFM-1b/>).
LFM-2b was ~2 B timestamped events for 140 k users; LFM-1b ~1 B for 120 k. They
were the obvious first choice for this theme, and Last.fm has closed the door —
which also means any mirror is licence-tainted. 30Music (31 k users, ~20 M
listening events + playlists + sessions, Politecnico di Milano) is likewise gone
from its host; the only "mirror" (`RecoHut-Datasets/30music`) contains a README
and a `.gitignore`.

MLHD+ (entry 4) is the surviving, MBID-resolved remnant of this family.

## 12. No-sequence / no-identity rejects

- **MSD + Echo Nest Taste Profile**: 48 M user-track play counts, no timestamps,
  no order. Cannot produce transitions.
- **MTG-Jamendo**: tags/audio only.
- **AcousticBrainz**: features only (already a feature source in this pipeline).
- **AotM-2011** (Art of the Mix, 100 k playlists): playlist order, no
  timestamps, and the LabROSA distribution page is 404; artist/title strings only.
- **Spotify Playlists Dataset** (Zenodo 2594557, Pichl/Zangerle 2015, 189 MB,
  **CC-BY-4.0**): `user_id, artistname, trackname, playlistname` — the
  #nowplaying users who published via Spotify. Cheap and free-licensed, but no
  timestamps, no track ids, and the row order does not guarantee playlist order.
  Possible small complement to #nowplaying, not a sequence source on its own.

---

## Newer material (2023-2026) that was checked and did not qualify

- **TalkPlay / RecSys Challenge 2026 (conversational music recommendation)**:
  `talkpl-ai/listening-history-filtered` on HF (2.1 M sessions, `track_ids[]` +
  user age/country/gender, 1.5 GB). The README is frontmatter only — no
  provenance, no licence, no source of the "listening history". Unverifiable,
  and the underlying playlists are MPD-derived. Not usable as-is.
- **Yambda-5B** (2025) — covered above; the most interesting new dump
  technically, blocked by opaque ids.
- **Deezer listening events** (2024) — covered above; blocked by opaque ids.
- **Music4All-Onion** (2022) — covered above; the only 2020s dump that combines
  timestamps, real user sequences and a name-level metadata companion.

Searches that produced nothing usable: HF dataset search for `playlist
continuation`, `listening sessions`, `sequential music recommendation`,
`scrobble`; ACM RecSys 2023-2026 challenge datasets (none with a public,
ordered, identified listening corpus — RecSys 2024's Deezer set is the anonymised
one above, RecSys 2026 is MPD-derived dialogue data).

---

## Recommendation

1. **Start with ListenBrainz.** It is the only CC0, MBID-native, genuinely
   per-listener sequence corpus at billion-event scale. Build a sampling reader
   over the Parquet tar (range requests + tar headers) before committing to any
   storage; prototype on the 235 MB sample dump, which already contains the
   tag/genre tables you need for the genre filter.
2. **Add #nowplaying as the cheap second source.** 39 GB, CC-BY, MBID per event;
   its gap semantics are weaker but its licence is unambiguous and the
   resolution work is already done.
3. **Use MLHD+ as an internal teacher/eval corpus, not a publishable source**,
   unless you get a written position on the non-commercial term.
4. **Keep MPD out of the published dataset.** Playlist-order adjacency without
   timestamps is strictly worse than the Deezer editorial source already in the
   pipeline, and its terms forbid redistribution.
5. **Do not spend time on Deezer 2024 / Yambda / MSSD.** They are large and
   modern but their identifiers are opaque; no amount of pipeline work recovers
   artist/title.

Open questions for you:

- Is a research-only (non-redistributable) source acceptable for the *teacher
  graph* (MLHD+, MPD), given that the published HF dataset would still derive
  only from CC0/CC-BY sources?
- For ListenBrainz, do we want all-time per-user histories (era spread, but the
  2002-2014 portion is import-polluted) or 2020-2026 only (cleaner, more
  contemporary genre mix)?
