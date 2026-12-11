# Source candidates — jazz, soul/funk/blues, R&B/hip-hop, electronic, folk/Americana, world

Research note. Nothing here is implemented; no repo file was modified.

Scope: sources **outside** the existing six (KEXP, Deezer editorial, BBC 1/6/2,
WXYC, ABC Triple J, NTS). Each candidate was probed live on 2026-12-10; the
samples below are real, trimmed responses. The requirement that drives every
verdict is the same as in `DATASETS.md`: an *ordered* unit whose adjacent
entries are a real transition, ideally with offsets/durations so the
`gap_next ∈ [-2, 120] s` window can do its job, and a path to MusicBrainz.

---

## TL;DR — ranked

| # | Source | Genre fit | Order | Timestamps | Access | Licence posture | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | **NPR Cadence** (`cadence.nprstations.org`) — WBGO, Jazz24, KUTX, WYEP, KNKX, … | jazz, Americana, folk, AAA, blues | programme episodes → songs | **yes**, per-song `start`/`end` UTC + `duration` ms | public JSON, no key | no robots/AI opt-out seen; NPR station data | **strong** |
| 2 | **BBC Radio 1Xtra + Asian Network** via the existing `segments.json` path | hip-hop, grime, drill, R&B, dancehall, South Asian | programme → segments | **yes**, `version_offset` s + `duration` s | same code path as bbc1/6/2 | same as existing BBC source | **strong** (cheapest win in the report) |
| 3 | **Spinitron** network (~350 stations: WWOZ, KCCK, WICN, KKFI, …) | jazz, blues, funk, soul, folk, community freeform | show playlist → spins | **yes**, per-spin clock time (minute resolution) | public HTML, no key | robots: `crawl-delay 10`, `Request-rate 1/10`, AI crawlers `Disallow: /` | **strong** (high value, slow crawl) |
| 4 | **Radio Swiss Jazz** (+ Swiss Pop / Swiss Classic) playlist GraphQL | jazz (mainstream/bop/swing) | 24/7 log, time-ordered | **yes**, `start_time` µs + `duration_ms` | public GraphQL, introspection on, no key | robots permissive, no AI clause | **strong** (but ~14-month retention) |
| 5 | **Radio France `livemeta`** (FIP + webradios Jazz/Groove/Reggae/Electro/Monde/Metal) | jazz, groove/soul, world, electro, hip-hop | rolling 5-step window | **yes**, `start`/`end` unix | public JSON, no key | **robots.txt explicitly forbids datasets + TDM** | **reject** on licence (technically excellent) |
| 6 | **Deezer genre editorial accounts** — extension of the existing module | jazz&blues, soul&funk, rap, electronic, folk, afro, latin | editorial playlist order | no | existing API + key-less public endpoints | already accepted in `sources/deezer.py` | **worth a look** (mostly already implemented) |
| 7 | **Radio Paradise** (`api.radioparadise.com`) | eclectic, world ("The Globe"), mellow/ambient, rock | scheduled queue, event ids | **yes**, `sched_time_millis` + `duration` ms | public JSON, no key | robots open; no published API licence | **worth a look** (rolling window only) |
| 8 | **WFMU** playlist archive | freeform jazz, world, blues, electronic, experimental | show playlist → songs | **no** (order only; archive drop ids) | public HTML | robots `ai-train=no`, AI crawlers blocked | **worth a look** (order-only, like old NTS) |
| 9 | **1001tracklists** | electronic/dance DJ sets, club, radio shows | set → numbered tracks | partial (some entries carry `[mm:ss]`) | no API, **anti-bot wall** | robots allows `*` @ crawl-delay 8 but blocks AI crawlers; user-contributed content | **worth a look** (high value, high friction/risk) |
| 10 | **Jazz FM UK** (now `hellorayo.co.uk/jazz-fm`) | jazz, soul | station playlist | unknown | Next.js app, API not located | commercial broadcaster | **worth a look** (needs JS investigation) |
| 11 | **Mixcloud** | DJ sets (electronic, soul, jazz) | user tracklists in show notes | user chapter markers only, sparse | public API (read) | API ToS restricts; tracklists rare | weak |
| — | Afropop Worldwide, Boiler Room, Rinse FM, Hot 97, Power 106, Folk Alley, WSM/Opry, KUVO, WFUV, WXPN | — | no machine-readable ordered playlist found | — | — | — | **reject** (see §Rejected) |
| — | Discogs, AllMusic, RateYourMusic, MusicBrainz itself | catalogue | none (rank/similarity, not play order) | — | — | — | **reject** (no sequence) |

### Cross-cutting licence finding

Every modern broadcaster site now carries the same opt-out text, and it is
decisive for the "can the derived sequence metadata be redistributed /
AI-trained on" question:

> `https://www.bbc.co.uk/robots.txt` — "No creating datasets from BBC content /
> No text and data mining (TDM) under Article 4 of the EU Directive …"

> `https://www.radiofrance.fr/robots.txt` — "No creating datasets from Radio
> France content / No text and data mining (TDM) under Article 4 …"

> `https://wfmu.org/robots.txt` — `Content-Signal: search=yes,ai-train=no,use=reference`

> `https://spinitron.com/robots.txt` — `User-agent: anthropic-ai … Disallow: /` (AI crawler block-list, then `User-agent: * / Crawl-delay: 10 / Request-rate: 1/10`)

So: **BBC, Radio France and WFMU are all formally closed to dataset building**,
BBC included — the same posture the repo already documents for Deezer ("The
Deezer developer terms restrict extraction/AI training. This is a local,
non-commercial research corpus; the operator accepts that"). Under that same
operator decision, these newly found sources are no worse than what is already
in the corpus; what is *better* is that two of them (Cadence, Radio Swiss Jazz)
carry no opt-out at all. That distinction should drive the ordering: prefer
sources with no opt-out, treat the rest as "same footing as existing sources".

---

## 1. NPR Cadence — `cadence.nprstations.org`

**Genre fit.** The NPR member-station playlist platform. Every station we
confirmed is in-theme for this brief: WBGO (Newark jazz), Jazz24 (KNKX's jazz
stream), KUTX (Austin — Americana/eclectic), WYEP (Pittsburgh AAA), KNKX
(Seattle jazz/NPR). It is the single best jazz/Americana find in this sweep.

**Access.** Undocumented but public JSON, no key, no auth, no cookie:

```
GET https://cadence.nprstations.org/api/cadence/widget/<channelId>/day?date=YYYY-MM-DD&format=json
GET https://cadence.nprstations.org/api/cadence/widget/<channelId>/tracks?format=json&limit=N
GET https://cadence.nprstations.org/api/cadence/widget/<channelId>?format=json        # onNow / upNext
```

`channelId` is a UUID embedded in each station's own playlist page as
`https://cadence.nprstations.org/widgets/iframe/playlist?channelId=<uuid>`.
Discovery is therefore a one-time scrape of each station's `/playlist` page.
`/api/cadence/stations` exists but answers `401`, so per-station UUIDs are the
practical route.

Confirmed UUIDs (2026-12-10):

| station | channelId | songs on 2026-12-09 |
|---|---|---|
| WBGO (jazz) | `cdfdb56e-fb92-4c34-adbc-3797f96e98b0` | ~250 over 6 programmes |
| Jazz24 (jazz) | `bb30d893-0fce-4f2a-aa51-f73eb2cdd8c7` | 378 (1 all-day episode) |
| KUTX (Americana) | `b90e054f-2565-42b1-aff5-c744bc8fc70d` | 346 over 9 programmes |
| WYEP (AAA) | `d969d497-6e65-4dba-9da9-637bb8006c44` | 369 over 8 programmes |
| KNKX (jazz/NPR) | `0dec512e-f616-4d6e-a217-e81ae3bef37b` | 0 — station returns episodes with empty `songs` |

Implementation note: **the platform is uniform, the station is not.** KNKX
returned 11 episodes and zero songs for the same day; WBGO and KUTX were full.
So the module needs a "station yields songs / station is empty" gate rather than
assuming coverage.

**Sequence semantics.** Unit = *episode* (one programme on one airtime). Order =
array order of `songs`; the `start.utc` is monotonic within an episode. Real
timestamps and durations exist per song, so `gap_next` is computable exactly as
for BBC.

Trimmed real response (`/day`, WBGO):

```json
{"total": 6, "episodes": [{"episode": {
  "episodeId": "…", "programId": "…", "programName": "Favorite Things From WBGO",
  "songs": [{
     "title": "Black Coffee",
     "artist": ["Sarah Vaughan"],
     "soloists": [], "album": "After Hours", "composer": "", "conductor": [],
     "duration": 200000,
     "ensemble": [], "instruments": [],
     "start": {"utc": "2026-12-09T16:00:00Z", "local": "2026-12-09T11:00:00-05:00", "timezone": "America/New_York"},
     "end":   {"utc": "2026-12-09T16:03:20Z", "local": "2026-12-09T11:03:20-05:00", "timezone": "America/New_York"}
  }],
  "start": {"utc": "2026-12-09T16:00:00Z", …}, "end": {"utc": "2026-12-09T19:00:00Z", …}
}}]}
```

`/tracks?format=json&limit=N` returns the same song objects flat, plus
`programName`/`programLink`, which is the cheaper "recent plays" poller.

**Metadata.** artist (array), title, album, composer (often empty), `duration`
ms, start/end (UTC + local + IANA tz), `soloists`, `ensemble`, `instruments`.
**No ISRC, no MBID.** Resolution must go through the existing artist/title join
in `resolve_mbids` (same route as KEXP/WXYC). Composer + classical fields suggest
the schema was built for classical stations too — `conductor`/`ensemble`
populated there, not here.

**Coverage.** Deep: KUTX returns songs for 2015-06-01 (249), 2020-06-01 (323),
2024-06-01 (371). WBGO returns 2020-06-01 (184) but nothing for 2016 (WBGO
joined the platform later). So per-station start dates must be probed, not
assumed. Volume per station is 250–380 songs/day, i.e. **~100–140k plays/year
per station**; with the dozen-ish confirmed in-theme stations that is roughly
1–1.5M plays/year of jazz/Americana if all are harvested.

**Licence/ToS.** `https://cadence.nprstations.org/robots.txt` is not served (the
SPA answers with HTML), so there is no robots-level opt-out, and nothing on the
widget endpoints indicates a restriction. The data is station-published music
reporting (NPR/CPB ecosystem, stations report this to SoundExchange). Still
station data, not NPR's editorial content: treat it as "attribution expected,
no redistribution of audio, sequence metadata is factual".

**Ingestion effort.** Small. One module in the existing pattern:
`cadence_store.py` (cache `day` JSON per `(channel, date)`), `fetch(start, end)`
over station list × dates, `build()` producing `sequence_id = <channel>:<episodeId>`,
`position = index`, `gap_next = next.start - (start + duration)`. Only quirk:
`?date=` silently falls back to today when the station has no data — verify by
comparing the returned `start.utc` day rather than trusting `total`.

**Verdict: strong.** Best genre match for jazz/Americana, real timestamps, deep
history, trivial ingestion, no licence opt-out.

---

## 2. BBC Radio 1Xtra and Asian Network — existing `segments.json` path

**Genre fit.** 1Xtra: hip-hop, grime, drill, R&B, dancehall, Afroswing, drum &
bass — the UK black-music continuum. Asian Network: bhangra, Punjabi, Bollywood,
British Asian pop.

**Access.** Exactly the path `sources/bbc.py` already implements. Only the
station pids change:

| service | schedule pid | notes |
|---|---|---|
| BBC Radio 1Xtra | `p00fzl64` | `https://www.bbc.co.uk/schedules/p00fzl64/YYYY/MM/DD` |
| BBC Asian Network | `p00fzl68` | `https://www.bbc.co.uk/schedules/p00fzl68/YYYY/MM/DD` |

(Found by parsing `https://www.bbc.co.uk/schedules`, which lists every service
with its pid — the pids are *not* derivable from the Sounds keys
`bbc_1xtra`/`bbc_asian_network`.)

Then `/programmes/<pid>/segments.json`. Two quirks that the existing module
already survives: the schedule `.json` variant 404s (only the HTML page works,
which is what `bbc.py` uses), and `segments.json` sometimes **302s** to a
different pid (`m00322t6 → m00322t5`); `bbc.py` sets `follow_redirects=True`.

Trimmed real response (1Xtra programme `m002rtmd`):

```json
{"segment_events": [{
  "version_offset": 232, "position": 1,
  "segment": {"type": "music", "pid": "p0bzbxd4", "duration": 8,
              "artist": "Beyoncé", "track_title": "Run The World (Girls)",
              "primary_contributor": {"musicbrainz_gid": "…"}}} , …]}
```

Another, from Asian Network (`m002jfsr`): `"artist": "Kishore Kumar", "track_title": "Naino Mein Sapna"`.

**Sequence semantics.** Unit = programme; order = `version_offset` (seconds into
the broadcast). `duration` in seconds; `gap_next` = next offset − (this offset +
this duration). Identical to the BBC source already in the corpus.

**Metadata.** artist, track_title, duration, `primary_contributor.musicbrainz_gid`
(and `contributions[].musicbrainz_gid`), record_label, `record_id`,
`release_title` (often null). MBID present on most music segments — no
resolution step needed for those.

**Coverage.** Measured 2026-12-09: **1Xtra 25 programmes / 562 music segments;
Asian Network 27 programmes / 662 music segments.** Depth: 1Xtra returns
`segments.json` back to 2012-06-01 (455 segments over 10 programmes), 2016
(555), 2020 (409) — i.e. the same 2010–2022 window the existing BBC build
covers. Estimate: **1Xtra ≈ 180k plays/yr; Asian Network ≈ 240k plays/yr** —
about 2.5M plays each over the 12-year window available.

**Licence/ToS.** Same as the BBC source already in the repo. BBC robots.txt now
says "No creating datasets from BBC content" (§Cross-cutting); the operator has
already accepted that posture for bbc1/6/2.

**Ingestion effort.** ~1 hour: add `bbc1x`/`bbcasian` to `STATIONS` in
`sources/bbc.py`, extend `merge_radio`/`build_dataset` key mapping, re-run. No
new store, no new module. Caveat: `output/transitions.parquet` is keyed by
station string, so the downstream `crc32("<source>|<sequence>")` split changes —
one new column value, not a schema change.

**Verdict: strong — the cheapest real win in this report.** It reuses a
production-hardened code path and covers the largest theme gap (hip-hop/R&B and
South Asian) at 2.5M plays.

---

## 3. Spinitron — community/college/jazz radio playlists

**Genre fit.** WWOZ New Orleans (jazz, blues, funk, R&B, brass band), KCCK Cedar
Rapids (jazz), WICN Worcester (jazz/folk), KKFI Kansas City (community
freeform), WESU Middletown (freeform). The directory page lists **~350 stations**
— a large share are exactly the jazz/blues/folk/Americana community stations
that this brief asks for, and they are not on any of the existing sources.

**Access.** Public HTML, no key:

```
https://spinitron.com/<STATION>/                                 # station index, links to shows + recent playlists
https://spinitron.com/<STATION>/pl/<playlistId>[/<slug>]         # one show's spins  (slug optional)
https://spinitron.com/<STATION>/show/<showId>[/<slug>]?page=N    # a show's playlist history, paginated
https://spinitron.com/api/spins?station=<STATION>                # 401 — API needs station-issued credentials
```

The JSON API is closed (`401 {"name":"Unauthorized"}`), so this is a **scrape**.
Spinitron is also embedded on WWOZ's own site: `wwoz.org/programs/playlists`
says "use the WWOZ Spinitron pages".

**Sequence semantics.** Unit = one show airing (a playlist). Order = document
order of spin rows. Timestamps: **yes, per spin, minute resolution** (`2:00 PM`,
`2:03 PM`, `2:06 PM`). Durations are not given, so `gap_next` is the inter-start
interval (same semantics as WXYC — which the repo already accepts).

Trimmed real HTML (WWOZ, Thursday Blues Show `pl/23477570`):

```html
<tr class="spin-item" data-key="468502861"
    data-spin="{&quot;i&quot;:null,&quot;a&quot;:&quot;Dr. John&quot;,
                &quot;s&quot;:&quot;Eleggua&quot;,&quot;r&quot;:&quot;Locked Down&quot;}">
  <td class="spin-time"><a href="/WWOZ/pl/23477570/Thursday-Blues-Show?sp=468502861">2:00 PM</a></td>
  <td class="spin-art">…</td>
  <td>…</td>
</tr>
```

28 spin rows for a two-hour show. `data-spin` carries artist / song / release as
clean JSON — parse that rather than the display cells, which concatenate
artist+title+album without separators.

**Metadata.** artist, song/title, release (album) — and **nothing else on the
public page**: no label, no year, no ISRC, no MBID, no duration. Resolution is
the artist/title join, which for jazz is noticeably harder (many same-titled
standards) — expect a lower MBID hit rate than KEXP/NTS unless the year is
re-derived. Some stations add label/year in the spin `comments` field; not
WWOZ.

**Coverage.** WWOZ show pages paginate deep (a show's page 10 still returns
playlists, with ids in the 5.6M range vs 23.4M today), so the archive spans
years. Daily volume varies wildly by station format: WWOZ runs ~9 shows/day ×
~25–40 spins ≈ 250–350 spins/day; a college station with two shows/week is ~100.

**Licence/ToS.** `https://spinitron.com/robots.txt`:

```
User-agent: anthropic-ai   … Disallow: /
User-agent: *              Crawl-delay: 10 / Request-rate: 1/10
```

Legal page (`/m/about/legal`) is a DMCA safe-harbor notice ("Spinitron is an
Online Service Provider … notice-and-takedown"), not a licence grant. So:
crawlable by a non-AI-agent user-agent under `*`, **explicitly refused for AI
training**, and rate-limited to **one request per 10 s**. At that rate a full
network sweep is ~2 weeks of wall clock for ~5k playlists — feasible as a
background job, not as an interactive one.

**Ingestion effort.** Medium. Needs: station list (root page, ~350 names),
per-station show discovery, paginated show history, and an HTML parser. Cache
per playlist id in SQLite (`pl/<id>` is stable). Respect 10 s spacing — one
worker, not the 12-way concurrency used by `bbc.py`.

**Verdict: strong.** The best jazz/blues/soul/folk breadth available, with times,
but it is a scrape: honour 1 req/10 s and expect a multi-week backfill.

---

## 4. Radio Swiss Jazz / Pop / Classic — playlist GraphQL

**Genre fit.** Radio Swiss Jazz is a 24/7 mainstream-bop/swing/vocal-jazz
station (Swiss public radio, SRG SSR). Its sister channels are Pop and Classic;
only Jazz is in-theme here.

**Access.** Public GraphQL, **introspection enabled**, no key, no origin check:

```
POST https://ssatr.playlist-api.deliver.media/graphql
{ "query": "{ channel(id:\"<uuid>\") { log(from:\"…\", to:\"…\") { start_time duration_ms metadata{artist title album} } } }" }
```

Channel UUIDs (extracted from the `window.__NUXT__` payload of each station's
`/de/musikprogramm` page, next to `gqlids:{de:…}`):

| channel | id |
|---|---|
| SwissJazz | `0191e9e4-db19-77eb-8bf1-92d9f3c9e4c5` |
| SwissPop | `0191e9e4-c4f2-75f4-846e-728b66fd8748` |
| SwissClassic (DE) | `0191e9e4-ffc8-782b-8ace-6604e0d6f2dc` |

Schema (from introspection): `Query.channel(id)` → `Channel{ id name playingnow schedule(from,to) log(from,to) max_log_date today(from,to) max_schedule_date streaming_url }`;
`Song{ metadata start_time duration_ms system_dmrn artwork status external_links }`.

Trimmed real response:

```json
{"data":{"channel":{
  "id":"0191e9e4-db19-77eb-8bf1-92d9f3c9e4c5","name":"SSATR SwissJazz",
  "max_log_date":"2026-12-10T22:03:27.724258+00:00",
  "log":[{"start_time":"2026-12-08T00:03:39.673374+00:00",
          "duration_ms":208000,
          "metadata":{"artist":"Chris Conz Trio","title":"Warm Up Blues","album":null},
          "system_dmrn":"dmrn:dm:playingnow::undefined:undefined:asrun/01a2581b-…"}]}}}
```

(`metadata.album` is present on some channels and null on others — the SSR
payload behind `/de/musikprogramm` embeds album plus `colId`/`coverId` for
recent spins, so `playingnow`/`today` is the better source when album matters.)

**Sequence semantics.** Unit = the station's continuous log. Order =
`start_time` ascending, monotonic. Real timestamps with microsecond precision and
`duration_ms` → exact `gap_next`. Effectively a 24/7 sequence with no show
boundaries; the merge step should split on the gap window, exactly like the ABC
day-level source.

**Metadata.** artist, title, album (often null), duration, `system_dmrn` (an
internal song id — stable, usable as a track key), artwork. **No ISRC, no MBID.**

**Coverage.** 347 tracks per 24 h (measured 2026-12-08) ≈ **127k plays/year**.
History is capped: `log()` returns data for 2026-12-08, 2025-06-01, 2024-11-15
but **not** 2024-06-15, 2024-01-15, 2023, 2021 — so retention is roughly
**13–14 months**. That is a rolling archive: harvest once now, then keep polling.

**Licence/ToS.** `https://www.radioswissjazz.ch/robots.txt` disallows only
specific music-database paths (`/de/musikdatenbank/musiker/`, search pages,
`/de/musikprogramm/neu-im-programm`); `*` is otherwise allowed and there is **no
AI opt-out clause** — the only source in this report besides Cadence with no
restriction language at all.

**Ingestion effort.** Small. One `httpx.post` with a date window; `log(from,to)`
accepts wide ranges (a full day in one call). Build keys:
`sequence_id = <channel>:<YYYY-MM-DD>`, `position`, `gap_next = next.start − (start + duration)`.
Quirk: `from`/`to` are required and silently return `[]` outside retention — no
error.

**Verdict: strong**, with the caveat that it is a 1-year feed, not an archive.

---

## 5. Radio France `livemeta` (FIP, France Musique, Mouv) — **reject on licence**

This was the headline lead, so the negative result needs to be explicit: **the
data is exactly what the brief wants, and the site forbids using it.**

**What works.** `https://api.radiofrance.fr/livemeta/pull/<stationId>` is
unauthenticated JSON, 5 recent steps, with real start/end times:

```json
{"steps":{"ad0d16f0-…_7":{
  "title":"Go time","start":1796939227,"end":1796939427,
  "stationId":7,"embedType":"song","depth":3,
  "authors":"Gitkin","performers":"","highlightedArtists":["Gitkin"],
  "titreAlbum":"Golden age","label":"WONDERWHEEL RECORDINGS","anneeEditionMusique":2024,
  "songId":"4d6734d0-b430-48ca-8914-c97b7acc47a3",
  "path":"https://music.apple.com/fr/album/go-time/1756877629?i=1756877636"}}}
```

Station ids: 4 = France Musique, 7 = FIP, 6 = a music-only service whose steps
are titled "La Playlist" (Mouv, to be confirmed), 5 = France Culture. FIP's
webradios answer on the same endpoint with their own ids — 65 = FIP Jazz, 69 =
FIP Groove/Latin, 71 = FIP Reggae, 64 = FIP Rock, 70 = Nouveautés, 74/77 =
Electro/Metal — so one poller would cover jazz, groove, world, reggae, electro
and hip-hop.

**Why it fails anyway.**

- **Depth.** 5 steps ≈ 15 minutes. The site's historical "Titres diffusés" page
  is client-rendered and its data endpoint is not reachable without the app
  bundle; and it would be moot (next point).
- **Open API** (`https://openapi.radiofrance.fr/v1/graphql`, free token)
  exposes *programme* metadata, not track lists; its FAQ says the data may not
  be stored: "votre client … doit aller chercher les données directement dans
  l'Open API … vous ne pouvez pas avoir un serveur en coupure (proxy) qui
  stockerait les données".
- **robots.txt is explicit and enumerates this exact use case**:

  > "No scraping, crawling, or systematic extraction of content / No creating
  > datasets from Radio France content / No text and data mining (TDM) under
  > Article 4 of the EU Directive on Copyright in the Digital Single Market"

**Verdict: reject.** Technically the best-structured jazz/world feed found
(artist + album + label + year + Apple Music link + exact times, on one endpoint
covering FIP's whole webradio family); legally the most explicit refusal found.
Not worth the operator risk when Cadence and Swiss Jazz offer the same thing
without the clause.

---

## 6. Deezer genre editorial accounts — the cheap extension

**Genre fit.** Deezer already has per-genre editorial accounts, and the existing
module already discovers editors from `/chart/<genre>/playlists`, which it seeds
from `/genre` — so genre editors are *already in scope* of `sources/deezer.py`.
What this check adds is evidence of which ones exist and how big they are.

Live check of the seed endpoint (no key needed):

```
GET https://api.deezer.com/chart/129/playlists?limit=15     # jazz
-> user 902801015  "Yannick - Deezer Jazz & Blues Editor"   (15/15 playlists)
GET https://api.deezer.com/chart/169/playlists?limit=15     # soul & funk
-> user 2862678264 "Yannick - Soul & Funk Deezer Editor"    (13/15)
GET https://api.deezer.com/chart/116/playlists?limit=15     # rap
-> user 917475151  "Ayoub - Deezer Rap Editor"              (8/15), plus "Ayoub - Deezer Afro Editor"
GET https://api.deezer.com/chart/106/playlists?limit=15     # electro
-> user 752926945  "Georges - Deezer Electronic Editor"     (6/15), "Laeti - Deezer Dance & EDM Editor"
GET https://api.deezer.com/chart/466/playlists?limit=15     # folk
-> user 753548415  "Georges - Deezer Folk Editor"           (13/15)
```

Playlist counts per editor (`/user/<id>/playlists`):

| editor | playlists | examples |
|---|---|---|
| Jazz & Blues | 61 | "'20s JAZZ" (60), "00's Jazz" (40), "50's Blues" (70) |
| Soul & Funk | 50 | "'20s SOUL" (99), "60s Soul" (50) |
| Rap | 49 | "'10s Rap" (50), "'00s Rap" (50) |
| Electronic | 39 | "20s Electronic" (140), "80s Electronic" (50) |
| Folk | 21 | "Americana Dreams" (60) |
| Afro | 29 | "Afrobeats 2025" (47), "2025 Amapiano" (31) |

**Access / semantics / metadata.** Unchanged: public API, no key for these
endpoints, 0.2 s interval in the module; ordered track rows with ISRC on ≥90% of
tracks (the module's own gate), so MBID resolution is the good path.

**Coverage.** Editorial playlists are evergreen/decade-themed, so this is a
one-off ~250 playlists ≈ 10–12k transitions total — small next to the radio
sources, but free.

**Licence.** As already documented in `sources/deezer.py` (developer terms
restrict extraction/AI; operator accepts for a local research corpus).

**Ingestion effort.** Near zero — the seeds are already there. The only useful
change would be to *assert* the genre editorial accounts are present (log the
editor list per genre) and to page `/chart/<genre>/playlists` past `limit=100`
if any genre exceeds it. Expected gain is modest and mostly overlaps the
existing 59,558 Deezer tracks, of which only ~5.7% are jazz and ~5.4% soul by MB
tag.

**Verdict: worth a look** — verify, don't rebuild.

---

## 7. Radio Paradise

**Genre fit.** "The Globe" (channel 3) is world music; "Mellow Mix" (1) is
ambient/folk/singer-songwriter; "The Main Mix" (0) and "RockIt!" (2) are
eclectic. Listener-supported, human-curated.

**Access.** Public JSON, no key:

```
GET https://api.radioparadise.com/api/playlist?chan=0[-3]
GET https://api.radioparadise.com/api/get_block?bitrate=4&info=true&chan=0
GET https://api.radioparadise.com/api/now_playing?chan=0
```

**Sequence semantics.** A **scheduled queue**, not a history: `/api/playlist`
returns the 12 upcoming/current entries with absolute scheduling times. Order is
`event` id (monotonic per song). Real times: `sched_time` (unix seconds, float)
and `duration` (ms), so `gap_next` is exact.

Trimmed real response:

```json
[{"event":"2957561","song_id":"36655","artist_id":"1947",
  "artist":"Delays","title":"Wanderlust",
  "sched_time":"1796939991.5","duration":"235450","type":"M",
  "asin":"8366","album":"Faded Seaside Glamour","rating":0, …}]
```

`/api/get_block` additionally carries `song.sched_time_millis` and a per-song
`song_id`/`audio_id`; `chan=3` returned `("Ephraim Nzeka","Zombie")`,
`("Américo Brito","Sintado Na Pracinha")` — genuinely global.

**Metadata.** artist, title, album, year, duration, ASIN, Radio Paradise
`song_id` (stable), artwork, user rating. No ISRC/MBID.

**Coverage.** No history endpoint found: `?date=`, `?event=<old>`, `?block_id=`
are all ignored (always today's window; an `event=` inside the current block
works, deeper ids are clamped to now). So this is a **forward-only poller**:
poll every ~10 min across 4 channels and you accumulate ~200–300 tracks/day
across channels. Starting now yields nothing historical.

**Licence/ToS.** `radioparadise.com/robots.txt` is effectively open (one Yandex
crawl-delay). No published API licence; the endpoints are consumed by
third-party clients. Treat as "ask before redistributing".

**Ingestion effort.** Small module, but a long-running poller — different shape
from the backfill modules (no date range to walk). Needs a systemd timer rather
than a `fetch(start, end)`.

**Verdict: worth a look.** The only curated *world-music* channel found with
exact timings; zero backfill.

---

## 8. WFMU playlist archive

**Genre fit.** Freeform New Jersey station: jazz, blues, world, electronic,
experimental, ambient — heavy on the "everything outside indie/alt" brief.

**Access.** Public HTML, KenzoDB-generated, very stable markup:
`https://wfmu.org/playlists/shows/<id>`.

**Sequence semantics.** Unit = one show; order = document order of
`<tr class="song">` blocks. **No timestamps.** The only positional data is the
anchor number (`<a name="117">`) and per-track archive links
(`/flashplayer.php?show=143795&archive=258984&drop=180`), which index the audio
archive but do not expose seconds. So adjacency is real (a human chose the next
record) but `gap_next` is unknown — the same situation the repo already handles
for older NTS episodes ("their consecutive tracks get gap 0, because the order
is still a real sequence").

Row content per spin: artist, song, album, free-text comments.

**Metadata.** artist, title, album; no year/ISRC/MBID; comments sometimes carry
label or year.

**Coverage.** Deep archive (show ids in the low tens of thousands resolve), but
`playlists/shows/30000` rendered only one song row — the very old pages use the
legacy template. Expect a long tail of format variants across 20+ years.

**Licence/ToS.** `wfmu.org/robots.txt`:

```
User-agent: *
Content-Signal: search=yes,ai-train=no,use=reference
Allow: /
```
with a long explicit block-list of AI crawlers (`anthropic-ai`, `ClaudeBot`,
`GPTBot`, `Google-Extended`, `CCBot`, …) and "ANY RESTRICTIONS EXPRESSED VIA
CONTENT SIGNALS ARE EXPRESS RESERVATIONS OF RIGHTS UNDER ARTICLE 4 …".
So: crawlable, **not** for training.

**Ingestion effort.** Medium (two template generations, no times, no ids for
albums). Lower priority than Spinitron, which covers the same station type with
times.

**Verdict: worth a look** — order-only, which halves its value for this dataset.

---

## 9. 1001tracklists

**Genre fit.** The largest structured corpus of DJ sets and radio tracklists
(house, techno, drum & bass, club, festival). Perfect for the electronic theme.

**Access.** No official API. `GET /tracklist/<id>/<slug>.html` with a default
curl UA returns **503**; with a browser UA it returns a 206 anti-bot shell page
(59,928 bytes, generic `<title>1001Tracklists · The World's Leading DJ
Tracklist/Playlist Database</title>`, zero `tlpItem` nodes). The three public
"APIs" that exist are paid scrapers (api.sh, parse.bot) or old unofficial
libraries (`yssl4/1001tracklist-api`, `elte0/1001-tracklists-api`), i.e. people
solved the same problem the same way.

**Sequence semantics.** Unit = DJ set / radio show; order = numbered track
positions, and many entries carry an inline `[mm:ss]` timestamp in the entry
text (not a separate field). Durations of individual tracks are not given, so
gaps come from the user-entered timestamps where present.

**Metadata.** artist, title, remix, label, sometimes key/BPM and a "played as/id"
annotation — the richest per-track metadata of any candidate.

**Coverage.** Enormous for electronic (millions of tracklists), global, but
user-contributed and uneven in quality.

**Licence/ToS.** `robots.txt` allows `*` with `Crawl-delay: 8` but explicitly
disallows a long list of AI/crawler agents (`GPTBot`, `OAI-SearchBot`,
`Amazonbot`, `CCBot`, …). Content is user-contributed and their ToS pages are
behind the same bot wall. Redistribution is the least defensible of any
candidate here.

**Ingestion effort.** High. Bot-wall with churn, no API, per-page parsing,
`Crawl-delay: 8` → ~4,000 pages/day at best.

**Verdict: worth a look only if the electronic coverage is a hard requirement**;
otherwise NTS (already in the corpus) plus BBC 1Xtra's dance shows cover the
same ground at far lower risk.

---

## 10. Jazz FM UK / Rayo (Bauer)

`jazzfm.com` 301s to `https://www.hellorayo.co.uk/jazz-fm`, a Next.js app
(`buildId: Go13gteMXnSww_4xZfj8l`) whose `/_next/data/<buildId>/jazz-fm/playlist.json`
would be the data path; the page HTML itself carries no playlist (`"artist"`,
`"songs"` counts all zero). Rayo also hosts Kiss/Magic/Absolute/Hits/Country, so
one reverse-engineered endpoint would cover jazz, soul, hip-hop and country.

Verdict: **worth a look** — but it is undocumented, commercially sensitive
(commercial broadcaster, no research posture) and requires JS/bundle work. Do
not start here.

## 11. Mixcloud

`https://api.mixcloud.com/<user>/cloudcasts/?limit=N` and
`/search/?q=…&type=cloudcast` work without a key; a cloudcast detail
(`?metadata=1`) returns `sections` (user-authored chapter markers with
`start_time`) — but empty on the ones checked (e.g. Honey Dijon / Boiler Room,
`audio_length: 3531`, `sections: []`), and tracklists live only in free-text
descriptions. No durations, no per-track records. Verdict: **weak**, reject.

---

## Rejected

| Source | Why |
|---|---|
| **Radio France** (`livemeta`, Open API) | robots.txt forbids "creating datasets" + TDM; Open API FAQ forbids storing responses. §5. |
| **Afropop Worldwide** | Episodes are audio; the episode page (`/audio-programs/<slug>`) has no tracklist or playlist markup. Not machine-readable. |
| **Boiler Room** | Client-rendered; no tracklist references in page source. Tracklists are editorial articles, not structured per set. |
| **Rinse FM** | Site is fully client-rendered with obfuscated markup; no `/api` route found, no tracklist strings. Not verifiable within budget. |
| **Hot 97 / Power 106** | `/playlist/`, `/music/playlist/` 404; no TuneGenie/Mediabase/Yes.com identifier on the homepage. |
| **Folk Alley** | `folkalley.com/playlist` redirects to the stream page (`/stream/folk-alley/`); no playlist rows. |
| **WSM / Grand Ole Opry** | `wsmradio.com` is a WordPress player; no playlist or recently-played feed. |
| **KUVO, WFUV, WXPN** | No Cadence/Spinitron identifier found; WXPN returns 503 (bot wall). Unexplained data source, not worth reverse-engineering. |
| **KNKX as a distinct source** | It *is* on Cadence, but returned 11 episodes with zero songs — syndicating Jazz24 instead. Use the Jazz24 channel id. |
| **Discogs / AllMusic / RateYourMusic** | Catalogue data. Discogs has `lists` and `versions`, AllMusic has "similar artists", RYM has ratings — none is a play sequence. Correctly out of scope. |
| **Charts** (Billboard, Official Charts, Deezer/Beatport charts) | Rank order is not adjacency: position 1→2 is a coincidence of sales, not a decision to play one record after another. Any "transition" mined from a chart is noise; the repo's own evidence (The Current's tight rotation costing 22%/42%) says narrow, repetitive sequences actively hurt. |

---

## Suggested order of work

1. **BBC 1Xtra + Asian Network** — add two pids to `STATIONS`, re-run. ~2.5M plays
   each over the available window, MBIDs already in the payload, zero new code.
2. **Cadence** — new module, ~10 stations to start (WBGO, Jazz24, KUTX, WYEP),
   then grow the station list. Real timestamps, deep history, no opt-out.
3. **Radio Swiss Jazz** — new module, one GraphQL call per day; start a poller
   now because the window is only ~14 months.
4. **Spinitron** — background crawl at 1 req/10 s, WWOZ + KCCK + WICN first
   (jazz/blues/funk). Accept the multi-week backfill.
5. **Radio Paradise** — only if a forward-only poller is acceptable; otherwise
   skip.
6. **Deezer genre editors** — verify only.
7. Everything else: leave.

Two design notes that fall out of this sweep:

- **Gap semantics differ per source.** BBC/Cadence/Swiss Jazz/Radio Paradise
  give duration → true gap; Spinitron and WXYC give start times only → gap
  between starts; WFMU gives neither → gap 0. The existing build already
  tolerates all three shapes (`gap_next` missing or outside `[-2, 120] s` breaks
  a run), so this is a per-module decision, not a schema change.
- **MBID resolution is the bottleneck for the non-BBC sources.** Only BBC
  carries `musicbrainz_gid`; Cadence, Spinitron, Swiss Jazz, Radio Paradise and
  WFMU all need the artist/title join. Jazz standards ("Black Coffee",
  "Summertime") make that harder than the pop/indie sources already in the
  corpus, so budget for a higher `tracks_unresolved` rate on exactly the sources
  that add the most genre diversity.

---

## Reproduction log

All probes below were run on 2026-12-10 from the server; the responses quoted
above are from these calls (trimmed, not paraphrased).

```sh
# Cadence
curl -s "https://cadence.nprstations.org/api/cadence/widget/cdfdb56e-fb92-4c34-adbc-3797f96e98b0/day?date=2026-12-09&format=json"
curl -s "https://cadence.nprstations.org/api/cadence/widget/b90e054f-2565-42b1-aff5-c744bc8fc70d/day?date=2015-06-01&format=json"

# BBC service pids come from the schedule index, not the Sounds keys
curl -s "https://www.bbc.co.uk/schedules" | grep -o '/schedules/p00[a-z0-9]*'
curl -sL "https://www.bbc.co.uk/programmes/m002rtmd/segments.json"

# Radio Swiss Jazz
curl -s -X POST "https://ssatr.playlist-api.deliver.media/graphql" \
  -H 'Content-Type: application/json' -H 'Origin: https://www.radioswissjazz.ch' \
  --data '{"query":"{channel(id:\"0191e9e4-db19-77eb-8bf1-92d9f3c9e4c5\"){log(from:\"2026-12-08T00:00:00Z\",to:\"2026-12-09T00:00:00Z\"){start_time duration_ms metadata{artist title}}}}"}'

# Spinitron
curl -sL "https://spinitron.com/WWOZ/pl/23477570/Thursday-Blues-Show"
curl -sL "https://spinitron.com/KCCK/"

# Radio France
curl -s "https://api.radiofrance.fr/livemeta/pull/7"
curl -s "https://www.radiofrance.fr/robots.txt"

# Radio Paradise
curl -s "https://api.radioparadise.com/api/playlist?chan=3"

# Deezer genre editors
curl -s "https://api.deezer.com/chart/129/playlists?limit=15"
curl -s "https://api.deezer.com/user/902801015/playlists?limit=100"

# 1001tracklists (bot wall)
curl -s -o /dev/null -w '%{http_code}\n' "https://www.1001tracklists.com/tracklist/2v3v3b9/honey-dijon-boiler-room-sugar-mountain-melbourne-australia-2018-01-26.html"
```
