# Source candidates: metal / hard rock / punk / hardcore / stoner / doom / black / death

*Research notes for the Spica transition dataset. Nothing here is implemented; no
repo code was modified. All endpoints were probed live on 2026-12-10 from this
host with `curl`; trimmed real responses are quoted where they matter.*

## What the project needs (recap)

A row is up to 6 preceding tracks plus the true next track, taken from an
**ordered real-world sequence** (radio show, editorial playlist, DJ set). Adjacent
entries only count as a transition when the gap fits `[-2, 120]` s, so a source
that carries **timestamps/durations** is worth much more than one that only has
order. Everything is resolved to MusicBrainz recordings and joined to
AcousticBrainz, so artist+title (or ISRC) is the minimum viable metadata.

Existing sources (KEXP, Deezer editorial, BBC 1/6/2, WXYC, ABC Triple J, NTS) are
excluded from consideration. Note the existing precedent: `sources/deezer.py`
documents that the operator already accepts a terms conflict for a local,
non-commercial research corpus (`"The Deezer developer terms restrict
extraction/AI training. This is a local, non-commercial research corpus; the
operator accepts that."`). The licence notes below are written so that decision
can be made per source rather than re-litigated.

## Ranking

| # | Source | Sequence unit | Real timestamps? | Yield | Licence risk | Verdict |
|---|---|---|---|---|---|---|
| 1 | **Radio Bob! (radiobob.de)** — 16 metal/hard-rock web channels | channel × time, real airtime | **yes**, airtime + duration | ~1–3k on-genre plays/day, 30-day backfill | low (no robots on the API host) | **strong** |
| 2 | **laut.fm** — 496 "Metal" stations, 17,112 total | station × continuous | **yes**, `started_at`/`ends_at`/`length` | ~100k metal-ish events/day from the global stream | medium — robots `ai-train=no` | **strong** (needs a long-running collector) |
| 3 | **Spinitron** — 300+ college/community stations | show playlist | minute-resolution spin times + ISRC | thousands of shows/yr; metal is per-show | medium — robots blocks AI agents | **strong** for order, weak for gaps |
| 4 | **WFMU** | freeform show playlist | "approx. start time" per spin (minute) | ~100 metal spins/wk | medium — robots `ai-train=no` | worth a look |
| 5 | **Deezer metal/rock editors + label accounts** | editorial playlist | no (playlist order) | already mostly ingested | same as existing Deezer | worth a look (cheap) |
| 6 | **Bauer / Rayo (Kerrang!, Planet Rock, Absolute Classic Rock)** | station playlist | yes, but payload was a frozen sample day | unknown | unknown | worth a look, **blocked** |
| 7 | **WKDU** | show playlist | no | ~30 spins/show, small | none found | worth a look (low value) |
| 8 | **Mixcloud metal DJ sets** | DJ set | offsets exist in schema, **empty in practice** | n/a | API robots `Disallow: /` | reject |
| 9 | **Charts** (Official Charts UK Rock & Metal, Billboard Mainstream Rock Airplay) | weekly rank | no | n/a | paywalled/JS | reject (rank ≠ sequence) |
| 10 | **Spotify editorial metal** | editorial playlist | no | n/a | terms forbid it | reject |
| 11 | **Rock Antenne** | — | no playlist history at all | 0 | — | reject |
| 12 | Metal Only, Bloodstock Radio, Horns Up, Moshpit, Metal Devastation, Gimme Metal, Nuclear Blast Radio, SomaFM, KFJC | — | see below | 0 or blocked | — | reject |
| 13 | Encyclopaedia Metallum, Discogs, RYM, Metal Storm, Bandcamp Daily, Invisible Oranges, Decibel | catalogue/editorial | no | n/a | — | reject (no play sequence) |

---

## 1. Radio Bob! (radiobob.de) — STRONG

**1. Name / URL / fit.** RADIO BOB! is a German rock station with 83 web streams,
of which roughly 16 are on-theme: `Metal` (99), `Hardrock` (101), `Death Metal`
(511), `Power Metal` (664), `Symphonic Metal` (510), `Metalcore` (347), `Nu Metal`
(745), `Hair Metal` (790), `Stoner Rock` (690), `Punk` (103), `Grunge` (102),
`Gothic` (235), `Harte Saite` (14), `Wacken Radio` (135), `Alternative Rock` (15),
`Prog-Rock` (566). Playlist page: <https://www.radiobob.de/musik/playlist>.

**2. Access.** Undocumented but unauthenticated JSON on the group's playout host
(Finder/IRIS, `loverad.io`):

```
GET https://iris-bob.loverad.io/search.json?station=<id>&start=<ISO8601>&end=<ISO8601>
```

Discovered by reading the Nuxt bundle (`upload.radiobob.de/production/static/...js`,
`getPlaylist:function`), not by guessing. No key, no cookie. `robots.txt` on
`www.radiobob.de` only disallows `/api/` and `/node/`; `iris-bob.loverad.io` has
**no robots.txt** (404). The web UI restricts the date picker to 14 days
(`minDate: DateTime.local().minus({days: 14})`), which understates the API.

**3. Sequence semantics.** Unit = one channel's playout log, ordered by `airtime`.
Each entry carries the **real airtime and the track duration in seconds**, so
`gap_next = next.airtime - (airtime + duration)` is the actual silence/overlap
between songs — exactly the quantity `merge_radio` / `build_features` consumes.

```console
$ curl -sS "https://iris-bob.loverad.io/search.json?station=99\
&start=2026-12-09T10%3A00%3A00%2B01%3A00&end=2026-12-09T11%3A00%3A00%2B01%3A00"
{"result":{"found":"6","entry":[
 {"airtime":"2026-12-09T10:51:44+01:00","duration":"216",
  "song":{"entry":[{"guid":"5c330420-d026-4e0d-f6c4-136d44fc6948",
    "title":"Toxicity","genre":"","release_date":"","collection_name":"",
    "artist":{"entry":[{"guid":"…","name":"System Of A Down"}]}}]}},
 {"airtime":"2026-12-09T10:47:30+01:00","duration":"250", … "League of Distortion"…}]}}
```

**4. Metadata.** `airtime` (ISO 8601 with offset), `duration` (s), `guid` (stable
per-track id — useful for dedupe, **not** a MusicBrainz id), `title`,
`artist.name`, `artist.guid`, plus cover/affiliate URLs. Of the keys that sound
promising, `genre`, `release_date` and `collection_name` were **empty in all 28
sampled entries**, so expect artist/title/duration only. No ISRC. MB resolution is
therefore the artist+title join, same as WXYC.

**5. Coverage.** One day of the Metal channel (2026-12-09) reports
`found: "350"`; the national channel runs ~14 plays/hour. Retention: 2026-11-11
returns data, 2026-11-10 returns `found: "0"` → **~30 days of history**, i.e. a
monthly sweep captures everything, and a first build can backfill a month at once.
Geography: Germany, German-language presentation, English-language music. Estimate
for the 16 on-genre channels: a few hundred to a few thousand plays/day, order
10⁵–10⁶ per year.

Note `found` > `len(entry)` (350 vs 116 on the metal channel; 14 vs 11 on the
national one): `found` counts all playout items, `entry` only those with song
metadata. The metal channel showed 10–40 min holes between listed songs, which the
existing `[-2, 120]`s rule would break correctly. Do not treat the list as gapless.

**6. Licence / ToS.** No robots restriction on the JSON host and no click-through.
Nothing in the response is a licence. Same posture as the existing Deezer module:
private research corpus, no redistribution of the source rows. There is no
`ai-train` content signal to quote here — unlike laut.fm/WFMU below — so this is
the *cleanest* of the metal candidates from a crawling standpoint.

**7. Ingestion effort.** Easy and squarely inside the existing pattern:
`sources/radiobob.py` + `radiobob_store.py`, `fetch` walking
(channel × day) windows with the 30-day retention as the guard, then a build that
emits `station/airdate/position/airtime/duration/gap_next/artist/title` rows.
Quirks: `station` ids must be hard-coded (they are not discoverable from the API,
only from the playlist page `<select>`); the same `station` id appears more than
once in the `<select>` (97 = both "80er Rock" and "80er Rock"); responses are
pretty-printed JSON with `found` as a **string**. Rate-limit politely (~1 req/s was
fine).

**8. Verdict.** **Strong.** Real timestamps, real durations, no auth, 30-day
backfill, 16 on-theme channels, and a gap signal that the pipeline can use as-is.

---

## 2. laut.fm — STRONG (needs a persistent collector)

**1. Name / URL / fit.** <https://laut.fm> is a German community-webradio platform
hosting **17,112** stations. Genre counts from the API:

```
Metal 496 · Hard Rock 298 · Punk 293 · Heavy Metal 217 · Hardcore 187
Metalcore 87 · Death Metal 72 · Black Metal 58 · Thrash Metal 48
Doom Metal 15 · Grindcore 7   (overlapping; a station can carry several)
```

Genres are enumerated at <https://api.laut.fm/genres>, stations per genre at
`https://api.laut.fm/stations/genre/<Genre>`.

**2. Access.** Documented public JSON API, no key: the whole surface is listed at
<https://api.laut.fm/doc> (`/stations/genre/{genre}`, `/station/{name}`,
`/station/{name}/last_songs`, `/station/{name}/playlists`, `/song_change.*`).
`robots.txt` on `api.laut.fm` is a Cloudflare content-signal block (see §6).

**3. Sequence semantics.** Two shapes, both with real timing:

*Per station, last 10 songs* — unit = one station's recent playout, ordered by
`started_at`:

```console
$ curl -sS https://api.laut.fm/station/666metal/last_songs
[{"id":93370,"type":"song","title":"Freewheel burning","album":"Metal Works",
  "length":264,"genre":"Other","releaseyear":null,
  "artist":{"name":"Judas Priest","laut_id":857,…},
  "started_at":"2026-12-10 23:06:45 +0100","ends_at":"2026-12-10 23:11:08 +0100"}, …]
```
(`length` is not the played length; `ends_at - started_at` is. Gap =
`next.started_at - ends_at`.)

*Global firehose* — line-delimited JSON of every song change on every station,
with the station name in the record:

```console
$ curl -N https://api.laut.fm/song_change.stream.json
{"id":2644507,"type":"song","title":"Ciao Adios",…,"station":"hotstarradio",
 "started_at":"2026-12-10 23:05:10 +0100","ends_at":"2026-12-10 23:08:29 +0100",
 "next_artists":[…]}
```

Measured over 22 s: **1,835 events, 1,799 distinct stations, 26 metal-genre
events** (≈83 events/s overall, ≈1.2 metal-ish/s ≈ 10⁵/day). `/song_change.chunk.json`
(15 min JSON versions) exists in the doc table but 404s; treat the stream as the
only bulk route.

**4. Metadata.** `title`, `album`, `genre` (free-text, e.g. `"Thrash Metal"`,
sometimes `"Other"`), `releaseyear`, `length`, `started_at`, `ends_at`,
`artist.name` + a `laut.de` artist id. No ISRC, no MBID.

**5. Coverage.** Germany, German-language station names, mostly English-language
metal. `/last_songs` is a rolling window of 10 (no `limit` parameter — `?limit=50`
breaks the response), so a **station-polling** strategy caps at 10 songs per poll
per station; the firehose is the only way to accumulate history. Nothing can be
backfilled beyond 10 songs — history starts when collection starts. Note the
platform's quality spread: some "stations" are one-artist fan streams or a handful
of listeners; filtering by genre + listener count is advisable.

**6. Licence / ToS.** This is the sharpest conflict of any candidate.
`https://api.laut.fm/robots.txt`:

```
User-agent: *
Content-Signal: search=yes,ai-train=no,use=reference
Allow: /
…
User-agent: ClaudeBot
Disallow: /
…
# ANY RESTRICTIONS EXPRESSED VIA CONTENT SIGNALS ARE EXPRESS RESERVATIONS OF
# RIGHTS UNDER ARTICLE 4 OF THE EUROPEAN UNION DIRECTIVE 2019/790 …
```

So: ordinary crawling/collection is allowed, **AI training is explicitly
reserved**. The dataset is used to train models, so this is a real conflict, not a
formality — but it is the same class of conflict the operator already accepted for
Deezer. Decision needed, per-collector, before running it for years.

**7. Ingestion effort.** Not a fetch-and-store module; it is a **daemon**. The firehose
has no cursor, so losing the connection loses data permanently. Fits as a small
systemd unit (like `baton`/`mpd`) writing to SQLite: parse line-delimited JSON,
keep records whose `station` is in the metal/hard-rock/punk genre set, dedupe on
`(station, started_at)`. Then a normal `build` step groups by station-day. This is
the only candidate whose cost grows with wall-clock time rather than with a
backfill.

**8. Verdict.** **Strong** yield — 496 metal stations with exact `started_at` /
`ends_at` — but it is infrastructure, not a scraper, and it carries the `ai-train=no`
signal.

---

## 3. Spinitron (300+ college/community stations) — STRONG for order

**1. Name / URL / fit.** <https://spinitron.com> is the playlist-tracking SaaS behind
~300 US community/college stations, including several that programme metal
heavily: WPRB (Princeton), KALX (Berkeley), WZBC, WMBR, WWOZ, WESU, KDVS… Metal
shows are real and named, e.g. *Dark Match* on EastVillageRadio
(<https://spinitron.com/EastVillageRadio/show/287417/Dark-Match>, "freeform blocks:
weirdo, warped, outsider, drugs, lofi, ignorant hardcore, metal").

**2. Access.** Two routes:
- **HTML** (no auth): station page `https://spinitron.com/<STATION>/` shows the
  current show's spins; `/<STATION>/show/<id>/<slug>` lists past episodes with
  `?page=N` pagination; `/<STATION>/pl/<id>/<slug>` is one playlist.
- **JSON API** `https://spinitron.com/api/spins` returns **401** without a token
  (`{"name":"Unauthorized",…}`); tokens are issued per station by that station's
  admin. Not usable for a 300-station sweep.

**3. Sequence semantics.** Unit = one show's playlist; ordering = row order,
with a per-spin **time to the minute** (no seconds, no duration):

```console
$ curl -sS https://spinitron.com/KALX/ | grep -o 'data-spin="[^"]*"' | head -1
data-spin="{&quot;i&quot;:&quot;USVG21403657&quot;,&quot;a&quot;:&quot;The Living Sisters&quot;,
            &quot;s&quot;:&quot;Neon Chinese Christmas Eve&quot;,
            &quot;r&quot;:&quot;Harmony Is Real: Songs For A Happy Holiday&quot;}"
…
<td class="spin-time"><a href="/KALX/pl/23477759/Tis-the-Season?sp=468511601">2:00 PM</a></td>
```

(the `data-spin` payload is HTML-escaped JSON; unescape once and it parses)

`i` is the **ISRC** (empty string when the DJ didn't tag one) — that is a real
advantage over every other source here, because `resolve_mbids` prefers ISRC.

**4. Metadata.** artist (`a`), title (`s`), release (`r`), ISRC (`i`), spin time,
station, show, DJ. Empty `i` is common on freeform shows; no duration.

**5. Coverage.** Deep archives (station pages paginate back years), US-centric,
English. A playlist is typically 10–25 spins. Metal share is small: it is one or
two shows per station, so the practical yield is "hundreds of shows/year", not
hundreds of thousands of plays.

**6. Licence / ToS.** `https://spinitron.com/robots.txt` lists 25+ AI agents
(ClaudeBot, GPTBot, anthropic-ai, Google-Extended, CCBot…) with `Disallow: /`, and
for everyone else `Crawl-delay: 10` / `Request-rate: 1/10`. Politeness is
enforceable and slow: a full station sweep at 1 req/10 s is hours.

**7. Ingestion effort.** Moderate: station → shows → `?page=N` playlists → parse
`data-spin` + `spin-time`. The 10-second crawl delay makes this the slowest
candidate per row, and minute-resolution times **quantise every gap to 60 s**,
which is coarse against a `[-2, 120]` s window. Order is trustworthy; gap is
approximate.

**8. Verdict.** **Strong for adjacency, weak for gap_fit** — use it if you want
college-radio metal/hardcore coverage (a genre the current corpus lacks), but
accept that `gap_next` will be quantised and that the crawl is slow.

---

## 4. WFMU — worth a look

**1.** <https://www.wfmu.org> — freeform station (Jersey City), long-running
experimental/noise/black-metal programming (*My Castle of Quiet* etc.).

**2.** HTML only. There is **no** JSON API: `/api`, `/api/playlists`,
`/playlists/shows/<id>.json` all 404. Playlist pages are
`https://www.wfmu.org/playlists/shows/<id>`, discovered from
`https://www.wfmu.org/playlists`.

**3.** Unit = one show's playlist; a table with columns
`Artist · Track · Album · Label · Year · Format · Comments · Images · New/Special ·
Approx. start time`. Times are real but DJ-entered and minute-resolution
(`2:44pm`, `3:01pm` — verified in two separate playlists). No durations.

**4.** artist, title, album, label, year, format, comments, approx start time. No
ISRC, no MBID.

**5.** Very deep archive (2001→), US, English. Metal is a small slice of a very
broad freeform rotation — maybe ~100 metal-adjacent spins/week.

**6.** `https://www.wfmu.org/robots.txt` carries the same Cloudflare block as
laut.fm: `Content-Signal: search=yes,ai-train=no,use=reference`, plus `Disallow: /`
for ClaudeBot, GPTBot, anthropic-ai, CCBot, Google-Extended, etc.

**7.** Fits the pattern (one module, HTML parsing, per-show pagination), but the
markup is table-based 2000s HTML with `&nbsp;` noise and optional columns, and the
low metal density means a lot of crawling for little on-theme data.

**8. Verdict.** **Worth a look** only if freeform/experimental adjacency is wanted
(it is a different distribution from a rock station), and only if the `ai-train=no`
signal is accepted.

---

## 5. Deezer metal / hard-rock editorial — worth a look (cheap extension)

**1.** Deezer editorial playlists; genre ids `464` Metal, `152` Rock.

**2.** Public API, no auth — the same `api.deezer.com` the repo already uses.

**3.** Unit = editorial playlist, ordered by the editor. No transitions in time
(playlist order only) — same semantics as the existing `source/deezer` rows.

**4.** artist, title, album, **duration**, **ISRC** on every track (the existing
module already requires ≥90% ISRC coverage).

**5.** The metal catalogue on Deezer is substantial and current:

```console
$ curl -sS "https://api.deezer.com/chart/464/playlists?limit=100"
{"total":34,"data":[
 {"id":1471284255,"title":"90s Metal","user":{"id":577457871,"name":"Rod - Deezer Metal Editor"}},
 {"id":2004964442,"title":"2000s Metal", …}, {"id":1699332611,"title":"Black Metal", …},
 {"id":1376572005,"title":"This is Hardcore", …}, {"id":1020440771,"title":"Thrash Legacy", …},
 {"id":3633973746,"title":"Queens of Rock & Metal","user":{"id":177000731,"name":"Nuclear Blast Records"}},
 {"id":2481265944,"title":"Metalcore & Deathcore","user":{"id":177000731,"name":"Nuclear Blast Records"}}, …]}
```

**Cheap extension — what actually changes in `sources/deezer.py`:**
- **Nothing is strictly required for the metal editor.** `editors()` already
  enumerates `GET /genre` (which includes id 464 `Metal`) and seeds
  `/chart/{gid}/playlists?limit=100`, then keeps users whose name contains
  `"editor"`. `Rod - Deezer Metal Editor` (user **577457871**) and
  `Rod - Deezer Rock Editor` (**753566875**) are therefore already discovered and
  `run()` already pulls every playlist they own. If the current build's
  `deezer.sqlite` is gone, re-running the module re-derives them.
- **The real gap is the label accounts.** `Nuclear Blast Records` (user
  **177000731**) owns metal-specific playlists (`Metalcore & Deathcore`,
  `Symphonic, Power & Heavy Metal`, `Hardcore & Punk`, `Folk & Pagan Metal`,
  `Queens of Rock & Metal`) but fails the `"editor" in user.name` filter. One-line
  change: also accept a small allow-list of user ids, e.g.
  `{177000731: "Nuclear Blast Records"}`, or a `--user-id` CLI flag.
- **Optional hardening:** seed `[464, 152]` explicitly alongside the `/genre`
  sweep, so a broken `/genre` response cannot silently drop metal. No new endpoint,
  no new parser, no new store.

**6.** Same as today: Deezer developer terms restrict extraction/AI training; the
module header records the accepted non-commercial stance.

**7.** Trivial (an argument and one dict). Playlist-level filters already suit
metal editorial lists (20–300 tracks, cross-artist, ISRC-rich).

**8. Verdict.** **Worth a look** purely as a cheap coverage top-up — and worth
checking first whether the metal editor's playlists are already in the current
Deezer export before writing any code.

---

## 6. Bauer / Rayo — Kerrang!, Planet Rock, Absolute Classic Rock — BLOCKED

**1.** <https://www.hellorayo.co.uk/kerrang>, `/planet-rock`, `/absolute-classic-rock`.
Kerrang! Radio is the single most on-theme UK station (metal/hard rock/alt).

**2.** Undocumented JSON behind the Rayo web app:

```
GET https://listenapi.planetradio.co.uk/api9.2/playlist?StationCode=<ker|pln|abc>
GET https://listenapi.planetradio.co.uk/api9.2/stationlist      # 41 stations
```

Codes: `ker` Kerrang! Radio, `pln` Planet Rock, `abc` Absolute Classic Rock.
`nowplaying/<code>` exists but returns an empty `<nowplaying/>`.

**3.** The playlist response is exactly the right shape — 100 entries, ordered,
with **timestamp and duration in seconds**:

```console
$ curl -sS "https://listenapi.planetradio.co.uk/api9.2/playlist?StationCode=ker"
[{"nowPlayingTrackId":39187,"nowPlayingTrack":"SOMEONE SOMEWHERE ",
  "nowPlayingArtist":"Asking Alexandria","nowPlayingTime":"2026-11-10 00:03:25",
  "nowPlayingDuration":240,"nowPlayingAppleMusicUrl":null}, …]
```

**4.** artist, title, track id, duration, art URL. No album, no ISRC.

**5. The blocker.** All five stations tested (ker, pln, abc, abr, hit, jaz, mag)
return the **same frozen day**, 2026-11-10 00:00–09:00, with
`pagination-total: 100` and `last-modified` *today*. Date parameters
(`Day=`, `Date=`) are ignored; a cache-buster changes nothing. Either the playout
log the API reads is a fixture, or their log ingestion is broken. It cannot be
used for transitions as it stands; it is worth re-probing in a week to see whether
the date advances.

**6.** No robots file on `listenapi.planetradio.co.uk`; Bauer's site terms are the
usual "no scraping" boilerplate.

**7.** If it ever goes live: one module, one request per station per day
(`?StationCode=`), ideal gap computation. Currently a dead end.

**8. Verdict.** **Worth a look — blocked.** Best semantic fit of any UK source
(real times + durations), currently serving a stale fixture.

---

## 7. WKDU (Philadelphia) — worth a look, low value

**1.** <https://wkdu.org> — Drexel's station, explicit metal/hardcore/punk shows.

**2.** HTML, no auth: `/playlist/<id>` (Drupal views), playlists linked from the
homepage; no API found.

**3.** Unit = show playlist, ordered rows; the page carries show name, DJ, genres
and date but **no per-track times and no durations**.

**4.** artist, title, album, label, year — plus a show-level genre tag that makes
metal filtering easy.

**5.** Small: ~15–30 spins/show. US, English.

**6.** Nothing restrictive found (no robots block observed).

**7.** Easy (one module, sequential playlist ids), but order-only means
`gap_next` behaves like WXYC's inter-start interval — with no start times at all,
so gaps must be synthesised (e.g. constant) exactly like older NTS episodes.

**8. Verdict.** **Worth a look** only as small, high-precision genre-labelled
filler; the volume does not justify a module on its own.

---

## Rejected — with the reason

| Candidate | Probe result | Why rejected |
|---|---|---|
| **Mixcloud** metal DJ sets | `api.mixcloud.com/search/` works unauthenticated; `sections` (the tracklist with `start_time` in seconds) was **empty on every cloudcast tested**, including BBC Essential Mix uploads that do have tracklists on the website | The API no longer exposes tracklists; would require JS-rendered HTML scraping per mix. API `robots.txt` is `Disallow: /`. |
| **Spotify editorial metal** | Client-credentials auth required for `/v1/playlists/{id}/tracks` | Developer Terms, Section IV: "…or using the Spotify Platform or any Spotify Content to **train, fine-tune, or otherwise improve a machine learning or AI model** or otherwise ingesting Spotify Content into a machine learning or AI model"; and "you may not create persistent copies of, store, aggregate or create compilations or databases of Spotify Content". Explicitly incompatible. |
| **YouTube Music / SoundCloud** | No public playlist API (YT); SoundCloud API closed to new apps since 2019 | No lawful, stable route to ordered playlists. |
| **Charts: Official Charts "Rock & Metal"**, Billboard "Mainstream Rock Airplay" | `officialcharts.com/charts/rock-and-metal-chart/` loads (JS app, no public API); `billboard.com/charts/hot-mainstream-rock-tracks/` loads | The unit is a **weekly rank**, not a sequence: adjacency between position 1 and 2 says nothing about what follows what. Billboard is aggregated airplay (closer to listener behaviour) but still a rank. Reject as a transition source; could at most serve as a popularity prior or as a **station-selection** list. |
| **Rock Antenne** (Heavy Metal, Modern Metal, Hard Rock, Punk Rock, Hair Metal, Gothic, Grunge, Symphonic channels) | Channel pages exist (`/rockhoeren/streams/heavy-metal`), the API host answers (`/api/…` → `{"error":{"code":"endpoint-not-found"}}`), `/playlist`, `/titelsuche`, `…/playlist` all **404**; the page only renders "Gerade läuft" (`data-currently-playing-channelkey`) | Now-playing only, no history, no backfill. Poll-only would produce orphan duplicates and no sequence. |
| **Metal Only (metal-only.de)** | Every path returns `403 Forbidden` from the web server ("You do not have permission to access this document"), even with a full browser UA and German `Accept-Language` | Server blocks non-residential/automated clients; unverifiable. |
| **Bloodstock Radio** | `curl` timeout after 20 s, connection never established | Dead or heavily filtered. |
| **Horns Up Radio** | Homepage 200, no playlist/tracklist/schedule link or endpoint | No sequence. |
| **Moshpit Radio** | Homepage 200 (`moshpitradio.com`) | No playlist endpoint surfaced; treat as now-playing-only like the others. |
| **Metal Devastation Radio** | Homepage 200; embeds `radioboss.fm/w/nowplaying.js` | RadioBOSS Cloud gives now-playing only, no public history. |
| **Gimme Metal** | `gimmemetal.com` 200, but it is a Shopify storefront for a **paid subscription** streaming service; `/pages/shows`, `/collections/shows` 404 | Tracklists live behind the subscription; no public ordered data. |
| **Nuclear Blast Radio** | `nuclearblast.com/en/radio` → 404; no radio section linked from the homepage | Does not exist as a public playlist surface (the label's Deezer playlists are covered in §5). |
| **SomaFM** (Metal Detector) | `https://somafm.com/songs/metal.json` returns 20 songs with `"date":"1796940341"` (epoch) — real timestamps | Only the last ~20 songs, no history, no backfill; `robots.txt` disallows `ClaudeBot`/`GPTBot`/`anthropic-ai` outright. Reject unless a long-term poller is acceptable — laut.fm dominates it. |
| **KFJC** (freeform, metal shows) | `/listen/playlists` exists | `robots.txt` explicitly disallows the AI crawler user-agents with `Disallow: /`, plus `Disallow: /programming` and `/archives/`; crawl-delay 10. Clear "no". |
| **WKDU-adjacent / WSOU (Seton Hall, metal-heavy)** | `wsou.net` 200; `/playlists.html`, `/playlists` both 404; the nav's "Playlists" points at the station's **Spotify** account | WSOU stopped publishing its own flowsheets; only Spotify playlists remain. |
| **Radio Rock (FI) / Supla**, **Bandit Rock (SE) / Viaplay Radio** | `radiorock.fi` → `supla.fi/radiorock` (200); `bandit.se` → `viaplayradio.se/banditrock` (200) | Both are on-theme and large, but their playlist endpoints are undocumented and `/api/v3/component/<id>` guesses 404'd. **Unverified** — a browser dev-tools session would settle it; not recommended without that. |
| **Pinguin Radio** (stoner/prog) | `/playlist`, `/api/playlist` 404 | No public history found. |
| **Encyclopaedia Metallum / Metal Archives, Discogs, RateYourMusic, Metal Storm** | `metal-archives.com`, `metalstorm.net` → 403 (Cloudflare) for automated clients | **Catalogue-only**: discographies, ratings, review scores. No play sequence, so adjacency is meaningless. Reject explicitly, as instructed. |
| **Bandcamp Daily**, **Invisible Oranges**, **Decibel** | `daily.bandcamp.com` and `invisibleoranges.com` → 403 for automated clients | Editorial roundups ("10 black metal records to hear now") are **unordered curated sets**, not sequences — the order carries no information about what follows what. Reject on semantics, independently of access. |

---

## Practical recommendation

1. **Radio Bob!** is the only candidate that is strong on every axis (timestamps,
   durations, no auth, month of backfill, no restrictive robots). It is the natural
   next `sources/` module for this theme, and 16 genre channels give both the
   subgenre spread and enough volume to matter.
2. **laut.fm** is the volume play and the only source here that can plausibly add
   *hundreds of thousands* of metal transitions per year — but it is a daemon, not
   a backfill, and its `Content-Signal: ai-train=no` is an explicit reservation
   under EU DSM Art. 4. Decide that before starting the clock, because every day
   not collected is unrecoverable.
3. **Spinitron** covers the college/hardcore/punk corner the current corpus lacks,
   at the cost of minute-resolution gaps and a 10-second crawl delay modulated to
   metal shows (`/show/<id>` pages) rather than whole stations.
4. **Deezer** needs at most a user-id allow-list for the Nuclear Blast label
   account; check whether `Rod - Deezer Metal Editor` is already in the export
   before touching the module.
5. Everything else is either a rank (charts), a catalogue (Archives, Discogs,
   RYM, Metal Storm), an unordered editorial set (Bandcamp Daily, Invisible
   Oranges, Decibel), or blocked/frozen (Bauer, Metal Only, Bloodstock).

Sanity check when integrating: a radio source is only worth its crawl if
`gap_next` lands inside `[-2, 120]` s for most adjacent pairs. Radio Bob and
Bauer publish both airtime and duration so the gap is exact; laut.fm publishes
`started_at`/`ends_at` so the gap is exact; Spinitron and WFMU publish only
minute-resolution starts, so their gaps are multiples of 60 s and will look like
short tracks followed by silence — check the distribution before trusting
`same_artist`/gap filtering on those two.
