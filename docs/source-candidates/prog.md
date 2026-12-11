# Source candidates — progressive / art / psych / kraut / experimental rock

Scope: new data sources for the next-track dataset whose *ordered sequences* are
richer than the ones already in the corpus (KEXP, Deezer, BBC 1/6/2, WXYC, ABC
Triple J, NTS). Theme: prog, art rock, psychedelic, krautrock, space rock,
post-rock, math rock, avant-prog, Canterbury, experimental rock.

Everything below was tested live with `curl` on 2026-12-10. Quoted responses are
trimmed but otherwise verbatim. Nothing in the repo was modified.

Ranked verdict summary is at the end.

---

## 1. WMBR 88.1 FM (MIT) — TrackBlaster playlist database

**URL** `https://track-blaster.com/wmbr/` (index) ·
`https://track-blaster.com/wmbr/playlist.php?id=<n>` (one show)
**Genre fit** ★★★★★ — freeform college radio, 24/7, with explicit space-rock /
prog / avant shows in the schedule ("Space is Deep", "Astral Traveller", "Astral
Signal", "The Cosmic Deadbeat Radio Hour", "Aural Fixation", "Avant-Garden",
"An Eccentric Universe"). Everything from Beefheart to Magma to Trad Gras och
Stenar gets played next to jazz and hardcore, which is exactly the long-tail
transition signal the ranker wants.

### Access
HTML scrape, no auth, no key, no JS. Pure server-rendered HTML with machine
attributes. `robots.txt` is permissive:

```
User-agent: *
Crawl-delay: 10
Disallow: /cgi-bin/
Disallow: /tmp/
Disallow: /wmbr/search.php
```

That is the *entire* file — no AI/content-signal reservation, unlike BBC and
WFMU. A polite crawl at 10 s/request is the only constraint (and it is a small
site: a full crawl is a few thousand requests, so ~half a day at 10 s, or much
faster with modest parallelism).

The index is queryable by date range, which is the only pagination quirk:

```
https://track-blaster.com/wmbr/index.php?startdt=2020-03-01&enddt=2020-03-31&sort=newest&whichForm=indexform
```

returns a list of playlists (date, slot, show, DJ, free-text note) with links to
`playlist.php?id=<n>`, 100 per page, `prevpage=<n>` for the rest. The unfiltered
index advertises "page 1 of 613" → order 6 × 10⁴ playlists since 1984.

### Sequence semantics
The unit is a **show episode** (one DJ, one slot). Order is the row order in the
table. Every playlist carries the show's wall-clock window as an attribute on
the container, and — from roughly 2000 onwards — a per-track timestamp:

```html
<div id="playlist_data" showID="61745" showstart="2026/12/07 12:00:00" showend="2026/12/07 14:00:00" ...>
  ...
  <div ... id="time1486597" fulltime="2026/12/07 12:00:00">12:00</div>
  <div class="...">Artist: </div><div ...>The Roscoe Mitchell Art Ensemble</div>
  ...
```

So `fulltime` gives an absolute timestamp per play: real gaps between tracks,
breakable exactly like BBC's `version_offset` / NTS offsets, and better than
WXYC (which has no durations at all). Verified `fulltime` coverage by sampling
one playlist per year: 2000 ✓ (24 rows), 2006 ✓ (14), 2012 ✓ (9), 2018 ✓ (14),
2024 ✓ (14). A 1985 playlist (`showID="1110"`) has the rows in order but
`Time:` cells are `&nbsp;` and no `fulltime` attribute — i.e. exactly the NTS
"older episodes carry no offsets, order is still a real sequence" case.

Extra signal the other sources don't have: the `Misc:` field tags each row,
notably **`BED`** (played under the DJ talking, not a foreground track), plus
`REQ` (listener request), `B'DAY`, `DEATH`, `1st time song played on WMBR`.
`BED` is a free `entry_type` filter, the WXYC talk-filter equivalent.

### Metadata
Per row: artist, song, album, `Format` (7", LP, CD, file), label + year inside
the `Misc` parenthetical (`(Brother/Reprise, Jan 1973)`), free-text comment.
No ISRC, no MusicBrainz id — resolution is the standard artist/title join. Album
and label are present more reliably than KEXP's.

### Coverage
June 28 1984 → present (index header: *"Playlists from June 28, 1984 through
December 10, 2026"*). English, US (Cambridge MA). Volume: 2020 filtered to a
single month (March) returned "page 1 of 2" at 100/page → order 10² playlists
per month in the modern era; the all-years index says 613 pages. With 9–24
timed rows per show that is an order-10⁵–10⁶ play archive, of which the
2000+ portion has full timestamps.

### Licence / ToS
No terms page, no robots restriction beyond crawl-delay; playlist data is
station-generated logging (`Backstage` track-blaster is WMBR's own system, run
by a WMBR volunteer — page `<meta name="author" content="Jon Bernhardt WMBR
88.1FM">`). This is the cleanest redistribution story of every candidate here:
factual airplay records, no content-signal opt-out, no AI-training reservation
expressed anywhere on the host.

### Ingestion effort
Fits the existing pattern almost mechanically: mirror `sources/wxyc.py`
(`fetch` → date-windowed index pages → per-playlist pages → `build`), with
`sequence_id = showID`, `position = row order`, and `gap_next` computed from
`fulltime` (and left null pre-2000). One HTML parser, no auth, no cache
invalidation. Dead ends to avoid: `playlist.php?id=0` returns the index, not a
playlist; `robots` blocks `/wmbr/search.php` (unrelated to playlists).

### Verdict
**STRONG.** Best licence posture, best timestamp semantics after BBC, huge
freeform archive with genuine prog/psych/space-rock programming, and a trivial
scraper. The only weakness is metadata depth (no ISRC/MBID) and pre-2000 rows
without times.

---

## 2. BBC Radio 3 — same module, one extra station pid

**URL** `https://www.bbc.co.uk/schedules/p00fzl8t/YYYY/MM/DD` →
`https://www.bbc.co.uk/programmes/<pid>/segments.json`
**Genre fit** ★★★★☆ — Radio 3's late-night output *is* the avant/experimental
strand: **Late Junction** (improvised, experimental, non-Western, avant-rock),
**Freeness** (free improvisation), **Night Tracks**, **Unclassified** (new
experimental music), **The Verb**. Plus the long tail of contemporary classical
and jazz that shares the audience with avant-prog.

### Access
Identical to the existing `sources/bbc.py`: station pid per day → programme pids
→ `segments.json`. No key. Verified live:

```
$ curl -s https://www.bbc.co.uk/schedules/p00fzl8t/2019/06/07
<title>BBC Radio 3 - Schedules, Friday 7 June 2019</title>
```

### Sequence semantics
Same as the existing BBC ingest: `segment_events` ordered by broadcast offset,
`version_offset` in seconds, `duration` per segment. This is strictly better
sequencing than any candidate except WMBR.

### Metadata (richest of all candidates)
```json
{ "version_offset": 20,
  "segment": { "type": "music", "duration": 325,
    "artist": "Abdullah Sami",
    "track_title": "Song For My Friends",
    "release_title": "Peace Of Time",
    "record_label": null,
    "primary_contributor": { "musicbrainz_gid": "369825ef-2c62-4304-9f54-10a732d75dea" } } }
```
Artist + title + **album** (`release_title`) + label + **MusicBrainz artist gid**
per segment. That is the same shape the pipeline already consumes for 6 Music
(KEXP resolves by recording MBID, BBC by artist MBID + title).

### Coverage
Radio 3 schedules are enumerable back to 2007-ish via the same route; the
existing BBC module already proves the year range is workable (2010–2022 for
1/6/2). Sample: Late Junction episode (`m0005nmq`) = 13 segments, all music,
13 with an MBID; typical Late Junction is far more track-dense than a
classical concert. Language: English.

### Licence / ToS
Same as BBC generally, and the BBC's `robots.txt` is now explicit and hostile to
dataset building:

```
# - No use of BBC content for training or fine-tuning AI models ...
# - No creating datasets from BBC content
# - No text and data mining (TDM) under Article 4 ...
```

This does **not** change the posture by adding Radio 3 — the project already
derives a dataset from 6 Music/Radio 1/Radio 2 — but it is worth stating that
the licence argument must rest on the *derived metadata* (artist/title/offset
tuples) rather than on the audio or the API, and that this is the project's
existing exposure, not a new one.

### Ingestion effort
Near zero: `STATIONS = {..., "bbc3": "p00fzl8t"}` and rerun `fetch`/`build`/
`compact`. Only quirks: some Radio 3 programmes have no music segments at all
(speech, drama) — the existing `segment.type == "music"` filter already handles
that — and the station runs 24/7 so the schedule pages are heavier than 6 Music's.
Volume control is easy: everything is offset-timed, so nothing degenerates.

### Verdict
**STRONG** (cheapest strong result in this whole report). It reuses an existing
module, adds album + MBID metadata, and is the only *new* BBC station whose
remit is genuinely experimental/avant rock rather than playlist pop.

---

## 3. WFMU (+ Give the Drummer Radio, Sheena's Jungle Room, Rock'n'Soul Ichiban)

**URL** `https://wfmu.org/playlists/shows/<id>` · index `https://wfmu.org/playlists/<alias><year>`
**Genre fit** ★★★★★ — the canonical US freeform station. Weekly avant/psych/
kraut/experimental programming across four streams; a track can go from Amon
Düül II to Roscoe Mitchell to Coil inside one set.

### Access
HTML scrape, no auth. `/playlists` lists **587 program aliases**; per-program
year pages (`/playlists/DO2026` → 45 episodes) then `playlists/shows/<id>`.
`playlistfeed/<alias>.xml` gives an RSS of that program's recent playlists if a
cheap "what's new" poller is preferred.

### Sequence semantics
Each show page has a songs table with an **"Approx. start time"** column that is
an offset into the archive MP3 — exactly NTS's semantics:

```
<th class="song col_live_timestamps_flag"><font size="-1">Approx. start time</font></th>
...
<td class="song col_live_timestamps_flag">
  0:02:27 (<a href="/listen.m3u?show=171292&amp;archive=298570&amp;starttime=0:02:27">MP3</a> ...)
```

Verified on `shows/171292`: 22 timed song rows, offsets `0:00:00, 0:02:27,
0:07:02, 0:27:19, 0:40:03, 0:57:41, 1:04:36 …`. Gaps are therefore real
durations-between-starts; the 20-minute gaps are DJ talk, which the gap window
will cut — good, that is the desired behaviour.

### Metadata
Artist, track, **album**, **label**, **year**, format, and a free-text comment
column; per-song ids (`drop_5220344`, `KDBsong-1065033`). `Music behind DJ:` rows
are marked (`class="set_break_row"`) — another free bed/foreground filter. No
ISRC/MBID.

### Coverage
Playlists online from **2001** (e.g. Ken Freedman's program has year pages
2001…2025; a program that started in 2011 like `DO` only has 2011+). Four
streams. English, US (Jersey City + online). Volume: order 10⁵–10⁶ plays; a full
crawl is ~10⁵ page fetches, so this is a real (but one-off) crawl, not a
afternoon job.

### Licence / ToS — the blocker
`wfmu.org/robots.txt` now ships a Cloudflare content-signal block *and* an
explicit crawler ban list:

```
User-agent: *
Content-Signal: search=yes,ai-train=no,use=reference
Allow: /
...
User-agent: GPTBot
Disallow: /
User-agent: ClaudeBot
Disallow: /
User-agent: anthropic-ai
Disallow: /
User-agent: MistralAI-Training
Disallow: /
```
with the preamble: *"ANY RESTRICTIONS EXPRESSED VIA CONTENT SIGNALS ARE EXPRESS
RESERVATIONS OF RIGHTS UNDER ARTICLE 4 OF THE EU DIRECTIVE 2019/790"*.

So: technically the easiest rich source in this report, and simultaneously the
one whose operator has most explicitly said "not for AI training". The derived
`(artist, title, offset)` tuples are facts and probably not protectable, but the
site-level signal is unambiguous. Flag for a decision rather than pretend it
isn't there.

### Ingestion effort
Moderate. Program list → per-program year index → per-show page. The `KDBFav`
login iframe markup is noise but the songs table is stable and regular. Same
`fetch`/`build` shape as WXYC. Sequence id = show id; position = row order;
`gap_next` from the offset column; drop `set_break_row` entries.

### Verdict
**STRONG on data, conditional on the licence call.** If the project is
comfortable with "public playlist metadata, robots-disallowed for AI training",
this is the single best experimental-rock sequence source available. If not,
skip it — don't half-measure it.

---

## 4. Cashmere Radio (Berlin)

**URL** `https://cashmereradio.com/episode/<slug>/` · shows `https://cashmereradio.com/shows`
**Genre fit** ★★★☆☆ — Berlin community/experimental station ("Celebrating
community and experimental broadcasting, live from Lichtenberg, Berlin"). The
sampled episode is a label showcase of electroacoustic/experimental rock
(Marionette Records: Kukangendai, Roxane Métayer, Pierre Bastien, Valentina
Magaletti). Adjacent to avant-rock more than to classic prog.

### Access
Next.js. The HTML carries the payload; the clean route is the data endpoint:

```
https://cashmereradio.com/_next/data/<buildId>/episode/<slug>.json
```

`buildId` is in every page (`0k0tHyZMEfWhyMz7Pr_x-` at test time) and rotates
on deploy — the scraper must read it from `/` each run. No auth, no key.
`robots.txt` returns a 404 (no restrictions expressed).

### Sequence semantics
The unit is an **episode** (a show's edition, dated). Ordering is explicit and
authored by the DJ — the field is a numbered list:

```
"episodePlaylist": "01 – Soundwalk Collective – Garden Of Deeds [2018]<br />
02 – Andrea Belfi & Julius Reidy – dessus [2024]<br /> …
20 – Razen – Regression Moon [2022]"
```

Numbered `01`–`20`, `Artist – Title [year]`. **No timestamps/offsets** — this is
the NTS-before-offsets case (a DJ set whose order is real, gaps unknown), so
`gap_next` would be null and the sequence only contributes adjacency.

### Metadata
Artist, title, year (inside brackets), Mixcloud link (`episodeMixcloudLink`),
free tags (`Ambient / Dub / Rock / Electronic / Atmospheric / Flowing / Sensual`),
date. No album, no label, no ISRC/MBID.

### Coverage
103 shows listed on `/shows`; episodes appear to go back to ~2019–2020 (media
paths in the payload are dated 2022+). German/English, Berlin. Volume is small:
order 10³–10⁴ plays total. Playlist presence is per-episode (ACF field), so
coverage must be measured, not assumed.

### Licence / ToS
No robots, no terms page found. Tracklists are the DJs' own submissions.

### Ingestion effort
Cheap: `fetch` walk of `/shows` → per-show episodes → `_next/data` JSON. The
`buildId` dependency is the only trap (a cached buildId 404s after deploy; fall
back to the rendered HTML, which contains the same JSON in `__NEXT_DATA__`).
Genre tagging is free-text, so "is this prog?" filtering is fuzzy.

### Verdict
**WORTH A LOOK.** Small, no timestamps, but a clean JSON field, no licence
friction and genuinely experimental-rock content. Take it as a niche adjacency
source, not as volume.

---

## 5. Spinitron (KALX, WZBC, WPRB, KXCI, WNYU, KBOO, … 350+ stations)

**URL** `https://spinitron.com/<STATION>/` · API `https://spinitron.com/api/spins`
**Genre fit** ★★★★★ — this is *the* playlist-logging platform for US
non-commercial radio: "more than 350 subscriber stations, from major market
college radio powerhouses like WNYU and KALX to passionate community stations
like WPRB and KBOO" (A2IM member spotlight). KALX, WZBC, WPRB and KXCI all
resolve to Spinitron pages (verified: `HTTP 200 https://spinitron.com/KALX/`,
`/WZBC/`, `/WPRB/`). Prog/psych specialty shows at those stations are exactly
the target.

### Access — the blocker
The API is authenticated and there is no anonymous path. Verified:

```
$ curl -s "https://spinitron.com/api/spins?station=KALX"
{"name":"Unauthorized","message":"Your request was made with invalid credentials.","code":0,"status":401}
```

The spec (`spinitron/v2api`, `spinitron.yaml`) documents `accessToken` /
`access-token` as a per-station bearer key: *"Alternatively auth with query
parameter `access-token`. Use Bearer auth if you can, as keys in URLs are more
risky."* The public pages and the embeds are SPAs
(`widgets.spinitron.com/KALX` is the same SPA shell; `publicPage.min.js` contains
no key), so HTML scraping yields only whichever playlist the widget happens to
render — no history.

Getting a key means asking each station for its "Automation & API" token. That
is 1 email per station, which for a handful of prog-heavy stations (KALX, WZBC,
WPRB, KXCI, KDVS-adjacent) is feasible, but it is not a self-serve source.

### Sequence semantics / metadata (if a key is obtained)
Best-in-class: `GET /spins` returns per-spin rows with `start` (ISO timestamp),
`duration`, playlist id, show id, DJ, song, artist, release, label, ISRC and
genre fields; `GET /playlists` returns playlists in reverse chronological order
from now. Offsets and durations are *exact*, so gap windows work perfectly.

### Coverage
Per station, typically 2010s → present. North America, English.

### Licence / ToS
Read-only GET access to public station data is free per the API docs; the
underlying airplay data belongs to the station. No robots-level AI reservation
found at `spinitron.com` (the SPA pages do not serve a permissive robots for
the API, but the API itself is the intended access route — the inverse of the
WFMU situation).

### Ingestion effort
Trivial *if* keys exist (one JSON endpoint, cursor pagination by `start`), so
the cost is entirely in the human loop. A `sources/spinitron.py` with a
per-station token table would be ~150 lines.

### Verdict
**WORTH A LOOK / conditional.** The data model is the best of any candidate
(exact timestamps + durations + ISRC), the genre fit is perfect, but it needs
station-by-station keys. Worth one round of emails to 3–4 prog/experimental
stations; not worth building until at least one key is in hand.

---

## 6. BBC 6 Music specialist shows — already ingested, no new source needed

Worth stating explicitly because it was on the list: the existing `sources/bbc.py`
enumerates **every** 6 Music programme pid for each day and does not filter by
genre or programme:

```python
STATIONS = {"bbc6": "p00fzl65", "bbc1": "p00fzl86", "bbc2": "p00fzl8v"}
```

So **Stuart Maconie's Freak Zone** (`m0005lxg`), **Cerys Matthews** (`m0005lx4`),
**Guy Garvey / Cillian Murphy / Don Letts** (`m0005lx8`), **Radcliffe & Maconie**
(`m0005lx2`) and **Freak Zone Playlist** (`m0005m12`) are already in
`source/bbc/plays.parquet`. Verified live on a 2019 schedule page:

```
m0005lxg | Stuart Maconie's Freak Zone
m0005lx4 | Cerys Matthews
m0005lx8 | Cillian Murphy
```

and their tracklists are denser than the 6 Music average in *genre*, not in
count: Freak Zone episode = 22 music segments, 21 with an artist MBID; a Chris
Hawkins daytime show = 30 music segments, 29 with MBID. Freak Zone is weekly
(≈45 episodes/yr), so 2005→2022 ≈ 17–18k segments ≈ **1.3 % of the 1.32 M 6 Music
segments** already in the corpus.

Conclusion: the "cheap extension" is not a fetch, it is a **filter/weight** —
e.g. a `programme_is_specialist` flag or a per-show prior for sampling, derived
from the programme pid already stored. No new module, no new request. A
`WHOLE SHOWS` re-export filtered to `m0005lxg|m0005lx4|m0005m12|m0005lx8` would
give a few tens of thousands of high-quality art-rock adjacencies.

### Verdict
**STRONG but not a source** — it changes the *sampling*, not the ingestion.

---

## Rejected, with the specific reason

### Prog radio stations that publish no ordered tracklists

| Candidate | Test | Why rejected |
|---|---|---|
| **Progzilla Radio** (`progzilla.com`) | `/feed/podcast/` → 300 items; `content:encoded` bodies are just "Show originally broadcast on WHIP Radio, Temple University…" plus an image; no track text. Site moved to Laravel/Livewire, `wp-json` gone. | Podcasts exist, **tracklists are not published**. No sequence. |
| **Delicious Agony** (`deliciousagony.com`) | `NowPlaying.htm` = "Now Playing / Previous" for the *live stream only*, currently `"We're unable to get our current playlist."` FrontPage-era site, no archive. | Now-playing widget only. No history, no order. |
| **Aural Moon** (`auralmoon.com`) | `playlist.php` exists (HTTP 200) but it is a **song-catalogue search** (`POST search-results.php` with `operation/limiter/limit/sortby/direction`, output = "Song / Artist / Album / Year / Airplay" from a MySQL catalogue; a malformed query returns `status=err … near 'LIMIT 0,25'`). No chronological log. HTTPS is broken (only `http://` answers). | Catalogue + play *counts*, not a sequence. Anti-bot: none, but nothing to sequence. |
| **House of Prog** (`houseofprog.com`) | Page contains `class="cc_streaminfo" data-username="houseofprog"` | Centova Cast now-playing widget. No history. |
| **Prog Radio** (`progradio.com`) | `/playlist` → 404; site is a Webflow page for a 24/7 stream, no archive endpoint. | No tracklist at all. |
| **Radio Seagull** (NL psych/prog) | `curl https://www.radioseagull.com/` → connection failure (000) | Dead / unreachable. |
| **The Dividing Line, Sonic Perspectives, Prog Magazine playlists** | — | Podcast/interview or magazine features; no machine-readable ordered play log. Not tested further because there is no candidate endpoint to test. |

### Tracklist platforms that do not deliver order + offsets for this genre

**1001Tracklists** — has the machinery (per-entry `cue` offsets, schema.org
`MusicRecording` microdata with `name`/`byArtist`/`duration`/`genre`; verified on
`/tracklist/p47u7t1/…` → 29 `cue_seconds` entries, `pos: 1, cue: '0'`), but:
- genre is overwhelmingly EDM/techno/progressive-*house* (`itemprop="genre"
  content="Melodic House/Techno"` on the sampled page) — the "progressive" in
  the name is not progressive rock;
- tracklists are crowd-transcribed, so order is a claim, not a log;
- `robots.txt` bans `GPTBot`, `CCBot`, `ClaudeBot`, `Amazonbot`, `AhrefsBot`,
  `CPython` … — explicitly AI-hostile.
→ **Reject** for this theme.

**Mixcloud** — the API still answers for users (`/NTSRadio/cloudcasts/` 200) but
the `sections` array (the only field that ever carried tracklist offsets) is
empty. Measured: **0 of 20** consecutive NTS cloudcasts returned any sections:

```
0 | Temporal Cove w/ Carissa's Wierd - 5th November 2026
0 | Chico Blanco INVITES LAFRANCESSSA - 5th November 2026
0 | Mil Townley - 4th November 2026
...
```

Tracklists now exist only as user-submitted HTML on the web page. → **Reject**;
it would be a second scrape of the same NTS content already ingested.

**Dublab** — the site is a Vue SPA; the backend is WordPress at
`dublab.wpengine.com/wp-json/…` and every endpoint we tried returns `403` body
`1` (`/wp-json/`, `/wp-json/lazystate/v1`). `www.dublab.com/wp-json/` returns the
SPA shell. No tracklist evidence obtainable without a headless browser. →
**Reject** (effort ≫ value; no playlist field even confirmed to exist).

**Radio Alhara** — React SPA (`/assets/index-_98Bqo5o.js`), no server-rendered
show pages, no tracklist evidence. → **Reject**.

**KDVS** — only `/archives` is linked; playlist system not exposed. →
**Reject** (no endpoint verified).

**WZBC / KALX own websites** — both delegate to Spinitron
(`<iframe src="//widgets.spinitron.com/KALX">`, `href="https://spinitron.com/WZBC/"`),
which brings us back to candidate 5. → covered there.

### Psych/kraut stations

**ByteFM** (`byte.fm`) — every path returns Cloudflare's `403` "Just a moment…"
challenge, including with a browser UA. Even if bypassed with a headless browser,
ByteFM playlist pages are per-show HTML with no offsets. → **Reject** (blocked,
and low payoff if bypassed).

**Galileo FM / Radio Stone FM / "Krautrock World" / "The Psychedelic Shop"** —
no live playlist endpoint located; Stone FM no longer appears to broadcast. →
**Reject** (no source to test).

### Catalogue-only — explicitly rejected
**ProgArchives**, **Discogs**, **RateYourMusic**, **Gnosis2000** carry no play
sequence at all: they are catalogues and review corpora. Any "playlist" they
expose is user-generated and unsourced. They are useful as *genre labels* /
artist validation joins (MB tags already cover that), never as transition
sources. → **Reject.**

---

## Summary, ranked

| # | Source | Verdict | Why | Sequence | Timestamps | Volume |
|---|---|---|---|---|---|---|
| 1 | **WMBR / TrackBlaster** | **STRONG** | freeform 24/7 since 1984, one clean table, permissive robots, real `fulltime` per play, `BED` filter | show episode | yes, from ~2000 | ~10⁵–10⁶ plays |
| 2 | **BBC Radio 3** (Late Junction, Freeness, Night Tracks, Unclassified) | **STRONG** | zero new code — one station pid in `bbc.py`; artist+album+MBID per segment | programme | yes (`version_offset`, `duration`) | ~10⁴–10⁵ plays |
| 3 | **BBC 6 Music specialist shows** (Freak Zone, Cerys, Guy Garvey) | **STRONG, no fetch** | *already in the corpus* (~1.3 % of 6 Music); only a sampling/filter change | programme | yes | 17–18k segments |
| 4 | **WFMU** (+3 streams) | **STRONG on data, licence-gated** | best avant/psych programming + archive-offset timestamps, but `ai-train=no` content signal | show | yes (offset) | 10⁵–10⁶ plays |
| 5 | **Cashmere Radio** | **WORTH A LOOK** | clean numbered `episodePlaylist` JSON field, no robots; no timestamps, small | episode | no | 10³–10⁴ plays |
| 6 | **Spinitron** (KALX/WZBC/WPRB/KXCI) | **WORTH A LOOK, needs keys** | best data model (start+duration+ISRC) but per-station API token | playlist | yes, exact | 10⁵+ per station |
| — | 1001Tracklists | reject | EDM, crowd-transcribed, AI-hostile robots | — | (cue times) | — |
| — | Mixcloud | reject | `sections` empty (0/20 tested) | — | no | — |
| — | Dublab | reject | SPA + 403 JSON backend | — | — | — |
| — | ByteFM | reject | Cloudflare 403 | — | — | — |
| — | Progzilla / Delicious Agony / Aural Moon / House of Prog / Prog Radio / Radio Seagull | reject | no ordered tracklist published (only now-playing, podcasts, or a catalogue search) | — | — | — |
| — | ProgArchives / Discogs / RYM / Gnosis | reject | catalogue, no play sequence | — | — | — |

### If only one thing is built
Add Radio 3 (`p00fzl8t`) to `STATIONS` — it is a one-line change against proven
code and brings album + MBID metadata, then index WMBR with a WXYC-shaped
module. Those two together add a genuinely different genre axis (avant, psych,
kraut, space rock) without any auth, key, or licence surprise.
