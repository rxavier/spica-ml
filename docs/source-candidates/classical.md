# Classical / early music / opera / orchestral / choral — source candidates

Research theme: ordered real-world sequences from the classical world. A row needs
`≤6 preceding tracks + true next track`, so a source only counts if the *unit* is
an ordered programme and the ordering is real (not alphabetical, not track-number
by chance). Timestamps/offsets/durations are what make the adjacency trustworthy.

Every candidate below was probed live (curl / small scripts, December 2026).
Nothing was assumed from documentation alone; where a source looked promising but
failed on licence, that is stated with the clause.

**Method notes**

- BBC: enumerated `https://www.bbc.co.uk/schedules/<station-pid>/YYYY/MM/DD` →
  `https://www.bbc.co.uk/programmes/<pid>/segments.json`, sampling one day per
  year 2010–2025 for Radio 3, plus 2026 days for every other music-carrying
  station.
- Resolution test: took real rows from each source and joined
  `normalise(artist), normalise(title)` against
  `data/data/mb/recordings.parquet` exactly as `resolve_mbids.py` does. Numbers
  below are measured on those samples, not estimates.

## Ranked summary

| # | Source | Genre fit | Sequence unit | Real times? | Span | Volume | Licence | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | **BBC Radio 3** | core classical/opera/early | programme | offset + duration | 2010→now | ~150 music segs/day, ~800k total | BBC ToS: permission needed for "metadata"/"computer analysis" — same posture as the existing `bbc.py` | **strong** |
| 2 | **ABC Classic + Classic 2** | core classical | day (no programme grouping) | `played_time` + duration | 2016→now | Classic ~140/day, Classic 2 ~270/day, ~1.5M total | ABC: "personal, non-commercial use only" — same posture as existing `abc.py` | **strong** (cheapest: same module) |
| 3 | **WQXR + Q2 (WNYC)** | classical / contemporary | implicit (show via `playlist_page_url`) | `iso_start_time` + `length` | 2020-01→now | 154k + 568k entries | NYPR: personal non-commercial copying; no AI clause; robots disallows `/api/` on www | **strong** |
| 4 | **YourClassical (APM/MPR)** | core classical | day | `played_at` + duration | ~2007→now | ~110/day × 2 streams | **explicit ban on scraping/caching/ML** | reject (data would be top-tier) |
| 5 | Sveriges Radio P2 | core classical | day | start/stop ms epoch | 2006→now | ~140/day, ~1.2M | **"shall not be stored… shall not be used for machine learning"** | reject |
| 6 | Radio France (FIP, France Musique) | classical + eclectic | grid "Step"/Track | start/end per step | ? | ? | **"must use the data immediately… not authorised"**; 1000 calls/day; key by manual approval | reject |
| 7 | Classical California (KUSC/KDFC) | core classical | programme block | `AirStarttime`/`AirStoptime` | ±1 day only | ~90/day/stream | site ToS unread; no archive | worth a look only as a forward collector |
| 8 | All Classical Radio (Portland) | core classical | programme block | `created_at` + `starttime` | 2026 only | ~80/day | WordPress site, no data ToS found | worth a look only as a forward collector |
| 9 | Carnegie Hall LOD | orchestral/choral/opera | **concert** (work order) | none | 1891→now | ~60k events, ~? work performances | **CC0** | worth a look, work-level only |
| 10 | Classic FM / Magic Classical (Global, Bauer) | core classical | "today" | none in HTML | today only | — | commercial ToS | reject |
| 11 | IDAGIO / Berlin Phil DCH / medici.tv / opera-house archives | classical/opera | concert/album | no | — | — | paywalled, no API | reject |
| 12 | Album-as-sequence (MB/Discogs/Naxos tracklists) | — | album | no | — | huge | varies | reject (see §13) |
| 13 | Catalogue-only dumps (Naxos, Discogs, IMSLP, Open Opus, Muziekweb, Operabase) | — | none | — | — | — | — | reject |

---

## 1. BBC Radio 3 (+ Radio 3 Unwind) — **strong**

### Access

Same mechanism the repo already uses for 6 Music / Radio 1 / Radio 2 — nothing new
to build:

```
GET https://www.bbc.co.uk/schedules/p00fzl8t/2023/03/15      -> programme pids in HTML
GET https://www.bbc.co.uk/programmes/<pid>/segments.json      -> 302 to the canonical pid, then JSON
```

No key, no documented rate limit; the existing `bbc.py` runs 12 concurrent
requests with backoff and the API tolerated a year-by-year sampler without 429s.
`segments.json` still 302-redirects to a sibling pid (brand → episode); the
existing client already sets `follow_redirects=True`, and `_get` returns the body
either way, so the current code works as-is.

**Station pids** (from `https://www.bbc.co.uk/schedules`), music segments measured
on 2026-06-10 (one day, all programmes):

| station | pid | music segs/day | note |
|---|---|---|---|
| BBC Radio 3 | `p00fzl8t` | 193 (2024 sample); 328 on Unwind below | **the target** |
| BBC Radio 3 Unwind | `p0hyc31m` | 328 | launched 4 Nov 2024, 24/7 classical |
| BBC Radio 2 | `p00fzl8v` | 347 | already ingested |
| BBC Asian Network | `p00fzl68` | 630 | pop/desi, out of theme |
| BBC Radio Cymru | `p00fzl7b` | 148 | pop/rock + some classical, out of theme |
| BBC Radio Ulster | `p00fzl8w` | 109 | out of theme |
| BBC Radio 4 FM | `p00fzl7j` | **0** | no music segments at all |
| BBC World Service | `p00fzl9p` | **0** | no music segments |
| BBC Radio 4 Extra | `p00fzl7l` | 19 | incidental (theme tunes/drama), not usable |
| BBC Radio Scotland / ALBA | `p00fzl6v` / `p00fzl67` | 0 | — |

So the answer to "is Radio 3 the cheap win?" is **yes**, and Radio 4/World Service
are **dead ends** — they publish no music segments, by design.

### Sequence semantics

Unit = one programme (a show episode), ordering = `version_offset` (seconds into
the broadcast). `duration` is the segment length, so `gap_next = next.offset -
(this.offset + this.duration)` is a true gap. This is exactly the shape
`bbc.py` already produces for the pop stations.

For classical, one programme is often an entire concert, and the segments are the
**movements**: e.g. programme `m001yykn` (2024-05-14) has 35 music segments, with
titles like "Piano Concerto no.20 in D minor, K.466 (2nd mvt)".

### Metadata (real, trimmed)

```json
{"segment_events":[{"version_offset":48,"position":1,
 "segment":{"type":"music","duration":175,"artist":"Trad.","track_title":"Ribers No 8",
  "track_number":"5","publisher":"NFI","record_label":"Dacapo","release_title":"Wood Works",
  "record_id":"n3f9m3","catalogue_number":null,
  "contributions":[{"name":"Trad.","role":"Composer"},
                   {"name":"Danish String Quartet","role":"Music Arranger"},
                   {"name":"Danish String Quartet","role":"Ensemble"}]}}]}
```

```json
{"version_offset":300,"segment":{"duration":575,"artist":"Wolfgang Amadeus Mozart",
 "track_title":"Piano Concerto no.20 in D minor, K.466 (2nd mvt)",
 "release_title":"Mozart: Piano Concertos 20, K466 & 27, K595; Mitsuko Uchida, The Cleveland Orche",
 "record_label":"Decca","catalogue_number":null,
 "contributions":[{"name":"Wolfgang Amadeus Mozart","role":"Composer"},
                  {"name":"Mitsuko Uchida","role":"Performer"},
                  {"name":"The Cleveland Orchestra","role":"Orchestra"},
                  {"name":"Mitsuko Uchida","role":"Director"}]}}
```

Fields present: composer (`artist`, plus `primary_contributor.musicbrainz_gid`),
work/movement (`track_title`), release (`release_title`), label
(`record_label`), catalogue number (usually null, sometimes set), duration,
offset, and a full **role-tagged credit list** (Composer / Orchestra / Ensemble /
Conductor / Performer / Music Arranger). No ISRC, no recording MBID (only the
*artist* MBID).

### Coverage (measured, one day per year)

| year | programmes | with music | music segments | with duration |
|---|---:|---:|---:|---:|
| 2010 | 13 | 3 | 46 | 0 |
| 2011 | 12 | 5 | 82 | — |
| 2012 | 12 | 8 | 136 | 63 |
| 2013 | 17 | 12 | 160 | — |
| 2014 | 11 | 9 | 157 | — |
| 2015 | 12 | 10 | 140 | — |
| 2016 | 12 | 10 | 141 | 140 |
| 2017 | 12 | 10 | 152 | — |
| 2018 | 13 | 11 | 161 | — |
| 2019 | 17 | 15 | 210 | — |
| 2020 | 15 | 12 | 170 | 170 |
| 2021 | 15 | 13 | 169 | — |
| 2022 | 14 | 12 | 164 | — |
| 2023 | 14 | 13 | 173 | — |
| 2024 | 15 | 14 | 199 | 199 |
| 2025 | 12 | 11 | 179 | — |

≈ **150 music segments/day average, 2010–2025 → ~800k segments over ~80k
programmes**. Durations are essentially complete from ~2014 on; 2010–2013 has
offsets but often no duration (gap computation degrades to "next offset", which
is still usable). Radio 3 Unwind adds ~250k more from Nov 2024.

Geography: UK; language: English (work titles in English form, e.g. "Piano
Concerto no.20 in D minor" rather than "Konzert").

### Licence

BBC Terms of Use, §8 "Using BBC content" (https://www.bbc.co.uk/usingthebbc/terms-of-use/):

> "When you need permission / To use any of the following things… Whole shows /
> Clips / Photos / Content from bbc.co.uk / Our logo and other branding /
> **Metadata** / **Anything plucked from our services to develop or train
> artificial intelligence or to do computer analysis** / Anything else that's
> protected by copyright. … you'll need to get permission."

This is a *new* explicit AI/data clause and it names metadata. It therefore
applies equally to the BBC source already in the repo — adding Radio 3 does not
create a new legal category, but it does increase the amount of data collected
under an already-uncomfortable clause. If the project ever wants a clean licence
story for the BBC slice, it needs written permission; that is a project-level
decision, not a per-source one.

### Ingestion effort

Near zero. `STATIONS` in `data/transitions/sources/bbc.py` maps `name -> pid`;
adding `"bbc3": "p00fzl8t"` and widening `--end` to today is the whole fetch
change. The build path already handles offsets, durations and gaps.

Two real gaps to close for classical:

1. `_music_segments` currently keeps only `artist`, `track_title` and the first
   artist MBID. For Radio 3 the `contributions` list is where the *performers*
   live; without it the DB will say "artist = Mozart" for everything. Either add
   a `performers` column (role-tagged join) or at least the first
   Orchestra/Ensemble credit.
2. Resolution: measured **56.6%** of Radio 3 segments resolve with the existing
   `normalise(artist)+normalise(title)` join (869 segments from 5 days) — lower
   than the pop sources because classical titles carry movement markers
   ("(1st mvt)") and catalogue numbers. Joining on the *performer* instead is
   worse (26.4%), because MB credits the recording with the performer in a
   different string form ("London Symphony Orchestra" vs "LSO"). Headroom: strip
   movement decorations, try the release title as an album hint, and fall back to
   work-level matching (§"Cross-cutting").

Verdict: **strong** — the cheapest classical win by far, with the best
composer/work/performer metadata of any source tested.

---

## 2. ABC Classic and Classic 2 — **strong**

### Access

The repo's `abc.py` already talks to
`https://music.abcradio.net.au/api/v1/plays/search.json` with `station=triplej`.
The same endpoint serves the classical networks — **one parameter change**:

```
GET .../plays/search.json?station=classic&from=2026-12-09T00:00:00Z&to=...&limit=100
GET https://music.abcradio.net.au/api/v1/services.json
```

`services.json` (10 items) lists: `triplej`, `unearthed`, `dig`, `jazz`,
`country`, **`classic`**, `doublej`, **`classic2`**, `kidslisten`, `h100`.
Public, keyless, no rate limiting seen at the sampler's concurrency (the existing
Triple J module already runs 64 threads against this host), CORS
`access-control-allow-origin: *`.

### Sequence semantics

Same as Triple J: one **day** is the unit, ordered by `played_time`, no programme
grouping; `merge_radio` splits at a >2 min gap. That is a bit lossy for classical
(long applause / interval) but workable. Each play carries `recording.duration`
so the real gap is computable.

### Metadata (real, trimmed)

```json
{"total":10000,"offset":0,"limit":3,"items":[{
 "entity":"Play","arid":"mpnjl3GYRd","played_time":"2026-12-10T22:00:56+00:00",
 "service_id":"classic",
 "summary":{"artist":"Vivaldi, Antonio","title":"Lute Concerto in D major, RV93",
   "properties":{"performers":"Slava Grigoryan (guitar), Benjamin Northey (conductor), Tasmanian Symphony Orchestra",
                 "label":"ABC Classic","year":null}},
 "recording":{"entity":"Recording","arid":"mt9kJNDQ6k","title":"Lute Concerto in D major, RV93",
   "duration":673,
   "artists":[{"name":"Tasmanian Symphony Orchestra","type":"performer","role":null},
              {"name":"Benjamin Northey","type":"performer","role":"conductor"},
              {"name":"Slava Grigoryan","type":"performer","role":"guitar"},
              {"name":"Vivaldi, Antonio","type":"primaryComposer","role":null}]},
 "release":{"title":"Baroque Guitar Concertos","record_label":"Deutsche Grammophon",
            "release_year":"1981","release_album_id":"480 6878"}}]}
```

Notable: composer and performer are **separate typed credits**
(`primaryComposer` vs `performer`+`role`), plus `record_label` and
`release_year` on the release. No ISRC, no MBID. `summary.artist` is the composer
(surname-first).

### Coverage (measured, 3 days per year, plays/day)

| year | Classic | Classic 2 |
|---|---:|---:|
| 2014 | ~15 (sparse) | — |
| 2016 | 9 | 249 |
| 2018 | 128 | 277 |
| 2020 | 132 | 273 |
| 2022 | 132 | 278 |
| 2024 | 159 | 277 |
| 2026 | 187 | 280 |

The API's per-query `total` caps at 10,000, so yearly totals must be summed daily.
Classic 2 (digital-only, movement-level) is **the bigger corpus**: ~270/day
since 2016 → ~1M plays; Classic main ~140/day since 2017 → ~500k. Combined ~1.5M,
2016–2026, Australia, English.

### Licence

abc.net.au conditions of use: content is "provided for your personal,
non-commercial use only" (ABC copyright statement; abc.net.au blocked direct
fetching from here, so this was read from a published copy of the ABC website
processing protocol). Exactly the same posture as the Triple J source already in
the dataset; no AI-specific clause was found. Redistribution of derived metadata
(composer/title/time) is a judgement call already made once for Triple J.

### Ingestion effort

Trivial: `STATION` is a module constant in `abc.py`; make it a list
(`["triplej", "classic", "classic2"]`) or add `--station`, and the rest
(pagination, 100/page, day loop, gap merge) is unchanged. The `clean_title()`
feature-stripping regex is pop-specific but harmless for classical.

Caveat: `summary.artist` is the composer, so the same 56–60% ceiling as BBC
applies to the existing resolver; consider using `recording.artists` to build a
performer-keyed variant.

Verdict: **strong** — highest volume-per-line-of-code in the whole list.

---

## 3. WQXR + Q2 (New York Public Radio) — **strong**

### Access

```
GET https://api.wnyc.org/api/v1/playlists/wqxr/?limit=100&offset=N
GET https://api.wnyc.org/api/v1/playlists/q2/?limit=100&offset=N
```

Public, keyless JSON, `count` + `__next` pagination, 30/page by default,
`limit=100` works. Offsets up to `count` work (154,111 for wqxr; 567,966 for q2);
`api.wnyc.org` has **no robots.txt** (404). `www.wqxr.org/robots.txt` does
`Disallow: /api/`, which is a signal about their site API, though we are hitting
a different host.

### Sequence semantics

One entry per aired recording, newest first, ordered by `iso_start_time` (with
`start_time_ts` epoch). No programme object, but each entry has
`playlist_page_url` containing the show slug and date
(`.../playlists/show/terrance-mcknight-guest-host-annie-bergen/2026/dec/10/`),
which is enough to group into shows if needed. `length` (seconds) gives the true
gap.

### Metadata (real, trimmed)

```json
{"count":154111,"__next":"/api/v1/playlists/wqxr/&offset=30",
 "results":[{"start_time_ts":1796939593.0,"iso_start_time":"2026-12-10T21:53:13+00:00",
  "stream":"wqxr","playlist_entry_id":6610884,
  "playlist_page_url":"http://www.wqxr.org/playlists/show/terrance-mcknight-guest-host-annie-bergen/2026/dec/10/",
  "catalog_entry":{
    "composer":{"name":"John Knowles Paine","pk":7560,"slug":"john-knowles-paine"},
    "conductor":{"name":"JoAnn Falletta","pk":4117},
    "ensemble":{"name":"Ulster Orchestra","pk":465},
    "soloists":[],
    "title":"Symphony No. 1 in C minor, Op. 23: IV. Allegro vivace",
    "length":656,"catno":"8559747","mm_uid":137926,"pk":39065,
    "reclabel":{"name":"Naxos"},
    "additional_composers":[],"additional_ensembles":[]}}]}
```

This is the richest classical schema of the lot: composer, conductor, ensemble,
soloist list, catalogue number, label, duration, and **`mm_uid` — an internal
"master/movement group" id that ties movements of the same work together**
(use it to know when an adjacency is within-work). No ISRC/MBID.

Second stream, Q2 (`/playlists/q2/`, 568k entries): same schema, genre is
contemporary/experimental classical (Hauschka, Vieux Farka Touré, Jeffrey
Zeigler) — on-theme for "contemporary classical" but broader.

### Coverage

- WQXR: 154,111 entries, oldest 2020-01-01T12:00 → now. Measured density 60–95
  entries/day (some days sparse).
- Q2: 567,966 entries, oldest 2020-01-04 → now, ~224/day.

Both are 24/7 so the physical limit is ~150–250/day; the WQXR archive looks like
it drops some entries (syndicated/overnight blocks). 7 years, New York, English.

### Licence

NYPR Terms of Use (https://www.wnyc.org/terms/): "You may copy and print content
for your personal, noncommercial use only, provided that you include all copyright
and other notices … and that you do not modify the content." No scraping/ML/AI
clause was found (unlike APM and SR). Combined with the `robots.txt` `/api/`
disallow on the www host, I'd call this **grey but not prohibited**: the derived
metadata (composer, title, times) is factual, and the API is the same one their
own web player uses. Still worth a note in the dataset card.

### Ingestion effort

New module (~120 lines): offset pagination, date-bounded backfill, and a
`show`/`date` sequence key from `playlist_page_url`. Two streams. Same shape as
`wxyc.py` (page → SQLite cache → build).

Resolution: measured **83%** (100 entries, composer+title). Caveat: MB matches
land on *some* recording of the work, not necessarily the aired performance, so
AB features will describe a different performance. Ensemble+title matched only
7%, so the performer route needs work-level matching.

Verdict: **strong** — best metadata, clean gap arithmetic, reasonable licence,
moderate volume.

---

## 4. YourClassical (American Public Media / Minnesota Public Radio) — reject

Data is excellent; the terms kill it.

- **Access**: server-rendered Next.js page per day:
  `https://www.yourclassical.org/playlist/<service>/<YYYY-MM-DD>`; the payload is
  inside `<script id="__NEXT_DATA__">`. Services: `classical-mpr`,
  `classical-24`. History back to at least 2008 (2008-06-01: 104 plays;
  2005-06-01: 0).
- **Semantics**: unit = day, `played_at` with timezone offset, `duration`
  "MM:SS"; measured start-to-start ≈ duration + 1–2 min announcement.
- **Metadata** (real):

```json
{"props":{"pageProps":{"day":"2024-01-15","service":"classical-mpr",
 "data":{"plays":[{"play_id":36276923,"played_at":"2024-01-15T23:33:14.000-06:00",
  "song":{"title":"Symphony No. 4","duration":"25:28","composer":"Robert Schumann",
   "conductor":"Riccardo Chailly","orch_ensemble":"Leipzig Gewandhaus Orchestra",
   "soloist_1":null,"soloist_2":null,"album":"Schumann (arr. Mahler): Symphonies 2 & 4",
   "record_co":"London/Decca","record_id":"4758352","album_mbid":null}}]}}}}
```

  Composer, conductor, orchestra, six soloist slots, album, label, catalogue
  (`record_id`), duration. `album_mbid` exists but is null in every row sampled.
  Granularity: whole works ("Symphony No. 4", 25:28), not movements.
- **Volume**: ~80–125 plays/day per service × 18 years ≈ 700k per service.

- **Licence (blocking)**, americanpublicmedia.org/terms:
  > "You are further prohibited from, and nothing in these Terms shall be
  > construed as granting you any license to, **scraping, crawling, caching, or
  > otherwise systematically or automatically processing any Content** made
  > available via the Services, **for any purpose, including for the purposes of
  > developing, training, or writing … any models, algorithms, machine learning
  > technologies/tools, artificial intelligence technologies/tools, or similar**."

Verdict: **reject**. This is the clearest prohibition of everything the project
does. Do not ingest it even though the schema is the best fit for classical
(whole-work granularity, clean performer fields).

---

## 5. Sveriges Radio P2 — reject (on licence)

Technically one of the best classical APIs found; legally barred.

```
GET https://api.sr.se/api/v2/playlists/getplaylistbychannelid?id=163
      &startdatetime=2024-01-15T00:00:00&enddatetime=2024-01-15T23:59:59&format=json
```

P2 = channel id **163** (`/api/v2/channels?format=json`). Keyless, no observed
limit, `size=500` works. Data back to at least **2006** (2006-03-05 sample: 136
songs/day), ~120–170/day.

```json
{"copyright":"Copyright Sveriges Radio 2026. All rights reserved.",
 "song":[{"title":"Konsert För Flöjt & Orkester Nr 1 G-dur Kv 313",
  "description":"Wolfgang Amadeus Mozart - Konsert För Flöjt & Orkester Nr 1 G-dur Kv 313",
  "artist":"Susan Palma, Orpheus Chamber Orchestra (New York)",
  "composer":"Wolfgang Amadeus Mozart","albumname":"Flötenkonzert Nummer 1",
  "recordlabel":"Dgg","starttimeutc":"/Date(1705356907000)/",
  "stoptimeutc":"/Date(1705358405000)/"}]}
```

Composer, performer string, album, label, exact start/stop (ms epoch) — perfect
for gap logic. Older entries lose `albumname`/`recordlabel` but keep times.

**Licence (blocking)** — SR open API terms
(https://www.sverigesradio.se/artikel/this-is-swedish-radios-open-api, retrieved
via the Wayback Machine):
> "The Material shall not be stored, downloaded, copied, or saved in any other way
> than as temporary copies …"
> "The Material shall not be used for machine learning without the prior consent
> of Swedish Radio."

Verdict: **reject**, unless someone wants to ask SR for consent (they name an
address for exactly that). Worth remembering as the "if we ever get permission"
source: 20 years, ~1.2M entries, Swedish/English.

---

## 6. Radio France (FIP, France Musique) — reject

- Docs: https://developers.radiofrance.fr/doc/en — GraphQL at
  `https://openapi.radiofrance.fr/v1/graphql`, header/query param `x-token`.
  Unauthenticated request returns `403 {"message":"Unauthorized: Missing x-token"}`;
  keys are granted manually after a project description ("Your request will then
  be processed by our teams").
- The grid does expose music: the glossary defines a **Track** step ("Morceau de
  musique — depending on the station, tracks are played more or less frequently")
  with start/end per Step, which is exactly what we want.
- **Blocking terms** (FAQ, https://developers.radiofrance.fr/doc/en/faq):
  > "No, each Open API client must use the data immediately following the query;
  > a cutoff server (proxy) that could store Open API data is not authorised."
  plus: "The number of calls to the Open API is limited to **1000 calls per day**,
  per API key."

1000 calls/day cannot cover FIP + France Musique history, and storage is
explicitly forbidden. Verdict: **reject**.

---

## 7. Classical California (KUSC / KDFC) — worth a look (forward-only)

`https://www.classicalcalifornia.org/playlist?stream=KDFC` is server-rendered
with the playlist embedded in the RSC payload (no API needed; ~800 KB HTML).
Entries carry start/end timestamps and rich credits:

```json
{"name":"Violin Concerto in G Op.3 #3 RV 310 - Antonio Vivaldi",
 "start":"2026-12-10T13:04:38-08:00","end":"2026-12-10T13:12:17-08:00",
 "extraInfo":{"MMID":"20536","Composer":"Antonio Vivaldi","title":"Violin Concerto in G Op.3 #3 RV 310",
  "Record_Company":"EMI","ALBUM":"Italian Concertos","Orchestra":"Scottish Ensemble",
  "Soloist":"Alison Balsom, trumpet","Conductor":null,
  "MMGroupID":"Antonio Vivaldi: Violin Concerto RV 310",
  "AirStarttime":"2026-12-10T21:04:38Z","AirStoptime":"2026-12-10T21:12:17Z"}}
```

`MMGroupID` is the work grouping (same idea as WQXR `mm_uid`). Streams: KUSC,
KDFC, `CC1_S01`, movie-music and holiday channels.

**Limitation**: the date slider only covers yesterday / today / tomorrow; `?date=`
is ignored (all probes returned 2026-12-10). So there is **no backfill** — only a
daily poll. Verdict: worth a look if we ever want a live collector; useless for
the historical corpus.

---

## 8. All Classical Radio (Portland) — worth a look (forward-only)

Found by reading the page's `playlist.js`:

```
GET https://daisy.allclassical.org/api/playlist/date/<YYYY-MM-DD>/
```

Keyless JSON, grouped by programme block (`starttime`, `endtime`, `hostname`),
with songs: `title`, `composer`, `soloist`, `ensemble`, `conductor`, `label`,
`catalog`, `duration` "HH:MM:SS", `album_title`, `prettytime`, plus `created_at`
to the second.

History is short: 2020/2021/2025-06 return empty; 2026-01-01 has a few entries,
2026-06-01 onward is full (~80/day). Verdict: worth a look as a live collector,
no backfill. (Site is WordPress; no data-specific ToS found.)

---

## 9. Classic FM / Scala→Magic Classical (Global, Bauer) — reject

- `https://www.classicfm.com/radio/playlist/` renders today's list server-side
  (Gbait/Global stack) with composer names and iTunes links; a "Yesterday" tab
  exists in the UI, but date-path patterns (`/radio/playlist/2024/01/15/`,
  `/yesterday/`) 404 and the day is not addressable. No JSON endpoint exposed.
- Magic Classical (ex-Scala) is Bauer/Rayo (`hellorayo.co.uk`); the playlist page
  is client-side and the API host (`api.hellorayo.co.uk`) does not resolve
  publicly.
- Both are commercial broadcasters with no archive and restrictive terms.

Verdict: **reject** (no history, no API, commercial ToS).

---

## 10. Other stations probed and found empty

Checked for a public playlist page; none usable as of Dec 2026:

| station | result |
|---|---|
| WGBH / CRB (Boston) | `/classical`, `/classical/playlist`, `/classical/playlists` all 404; no playlist link in the classical page |
| WETA Classical (DC) | `/classical/playlist` 404 |
| WFMT (Chicago) | site behind Cloudflare (403); undetermined but automation-hostile |
| RTÉ Lyric FM | `/lyricfm/playlist` 404 |
| RNZ Concert | `/concert/playlist` 404 |
| WQXR sibling streams (`operavore`, `americanstandards`, `wnyc`) | 404 on the playlists API |
| NPO Radio 4 (NL) | all playlist paths 404 (Next.js app, no public data route found) |
| NRK P2 / Klassisk (NO) | no playlist endpoint in `psapi.nrk.no`; third parties scrape the site |
| WDR 3 / BR-Klassik / SWR2 / hr2 / NDR Kultur | guessed paths 404; ARD stations have no common playlist API |
| Český rozhlas Vltava | `api.rozhlas.cz/data/v2/playlist/...` exists only for **Radio Wave**, not Vltava |

These are not proofs of absence, but each would need bespoke scraping with no
documented licence — not worth it given the four strong options above.

---

## 11. Video/streaming and opera houses — reject

- **IDAGIO**: an undocumented metadata API is publicly reachable
  (`GET https://api.idagio.com/v2.0/metadata/recordings/<id>` returns work,
  movements, performers, album — 200 OK, no auth). But there is no public
  *sequence* endpoint: playlists require a logged-in account
  (`/v1.0/personal-playlists/`), and the concert hall is subscription video. No
  licence for bulk use.
- **Berlin Phil Digital Concert Hall**: public concert pages list programme order
  and works, but content is paywalled, there is no API (`/api` 404), and the
  concert id I tried 404'd. Would need scraping of ~2,000 concert pages with no
  redistribution licence.
- **medici.tv**: no API, no tracklists.
- **Opera house archives** (Met Opera, ROH Collections): performance/cast
  databases. They give *works per evening* and sometimes act structure, not
  track-level sequences, and no durations/recordings.

Verdict: **reject** for this dataset.

---

## 12. Carnegie Hall performance history (linked open data) — worth a look

- **Access**: bulk dumps on GitHub (`CarnegieHall/linked-data`, bi-weekly
  releases), plus a SPARQL endpoint at `data.carnegiehall.org/sparql` and
  dereferenceable URIs.
- **Sequence**: an *event* (concert) has ordered *work performances*
  ("each presentation of a work during an event"), with performers attached to
  the work performance. ~60,000 events, 1891→present, ~110,000 works.
- **Metadata**: composer, work, performers, venue, date/time. **No durations, no
  recordings, no timestamps.**
- **Licence**: the repo README states the dataset and schema are released under
  **CC0 1.0** ("Carnegie Hall is releasing this performance history dataset and
  schema with a Creative Commons CC0 1.0 Universal Public Domain Data
  Dedication"). That is the cleanest licence of anything in this report.

Verdict: **worth a look**, but only as a *work-level* auxiliary: it can teach
"which work follows which in a curated concert", not "which recording follows
which". Mapping a work to a recording is one-to-many and loses the transition
identity the ranker needs. If we ever add a work-level objective, this is the
first place to go.

---

## 13. Album-as-sequence (classical albums, movements) — reject

Tempting because MusicBrainz already has every tracklist, but it does not survive
the project's own definition of a transition:

- **Within a work, order is deterministic.** Movement 2 always follows movement 1.
  Adjacent pairs inside a symphony/concerto/set are not a curator's choice; a
  ranker trained on them learns "after Allegro comes Adagio", which is trivially
  predictable from the work title and adds no transferable signal. It also
  inflates the dataset with near-zero-entropy rows.
- **Track order is a manufacturing decision, not a play decision.** Multi-work
  recitals are ordered by the label (often by duration balancing or star power),
  and box sets / "complete works" releases order by catalogue number. Those
  sequences are real but are not what a radio programmer or DJ chose.
- **No timestamps.** MB tracklists give track lengths, but there is no notion of
  a gap (applause, announcements), so `gap_next` is unavailable or meaningless.
- **Distribution mismatch.** Radio classical plays whole works or single
  movements with talk between them; albums are gapless. A model trained on albums
  would see an adjacency distribution the target task never produces.

Verdict: **reject as a source**. The same argument applies to the *within-work*
pairs that Radio 3 will produce (movements are listed separately). If Radio 3 is
ingested, add a flag from `release_title`/work grouping (and WQXR's `mm_uid`,
Classical California's `MMGroupID`) so within-work movement pairs can be excluded
or down-weighted at training time. That is cheaper than building a worse corpus.

---

## 14. Catalogue-only dumps — reject (explicitly)

None of these contain ordered listening sequences; they are metadata or scores.

| source | what it is | why rejected |
|---|---|---|
| Naxos (label/library) | commercial catalogue + streaming | no public API/dump, no sequences, paid |
| Discogs dumps | monthly XML releases with ordered tracklists | tracklist order = album order (§13); no play events; classical credits are crowd-sourced and noisy |
| IMSLP | public-domain scores | scores, not recordings or plays |
| Open Opus | composer/work catalogue API | catalogue only; useful for composer disambiguation, not sequences |
| Muziekweb (NL) | catalogue of recordings/works | catalogue only; API not reachable here anyway |
| Operabase / Bachtrack | performance listings | upcoming/season listings, no ordered track-level history |

Discogs in particular looks attractive for classical (huge, well-tagged) but it
is exactly the "album as sequence" trap at scale.

---

## Cross-cutting: MusicBrainz resolution for classical

Measured with the repo's own matcher on real rows:

| source | key tried | matched |
|---|---|---:|
| BBC Radio 3 (869 segments, 5 days) | composer + title | **56.6%** |
| BBC Radio 3 | performer + title | 26.4% |
| WQXR (100 entries) | composer + title | **83.0%** |
| WQXR | ensemble + title | 7.0% |
| WQXR | title only (ceiling) | 41% of distinct titles present |

Interpretation:

- Classical sources put the **composer** in the `artist` slot; MB often does too
  (many classical recordings are credited to the composer), which is why
  composer+title scores well on WQXR.
- But a composer+title hit is a **work match, not a performance match**: it can
  land on a different orchestra/recording than the one aired, so the
  AcousticBrainz vector describes a different performance. Acceptable for a
  "next work" objective; wrong for "next recording".
- BBC titles carry movement decorations ("(2nd mvt)", "IV."), which the current
  normaliser does not strip — cheap wins are: drop parenthetical movement
  markers, try `release_title` as an album hint, and fall back to MB *work* →
  canonical recording for unmatched rows.
- None of these sources carry **ISRC**, so the repo's exact ISRC fast path does
  not help; everything goes through the fuzzy artist+title index.

## Recommendation

Add **BBC Radio 3** first (one pid, existing code, ~800k segments), then **ABC
Classic + Classic 2** (one constant, ~1.5M plays), then **WQXR + Q2** (one small
module, ~720k entries, best metadata). These three are complementary: UK public
broadcaster, Australian public broadcaster, US commercial-free classical station,
with genuinely different programming conventions.

Treat YourClassical, Sveriges Radio and Radio France as **excluded by terms** —
their data is excellent and they are worth re-visiting only if someone obtains
written permission. Do not build on album tracklists or Carnegie Hall concerts
without first deciding how work-level transitions map onto recordings.
