# Source expansion — December 2026 reconnaissance

Four parallel surveys (US jazz/blues, US freeform/Americana, European radio, world/mixes),
each capped at a few requests per site. The bar every candidate had to clear:

1. **Backfillable** — a date/archive route that returns *old* data. Current-only is a poller.
2. **Ordered sequence with a gap signal** — broadcast order, ideally with start times or
   durations, so runs can be cut at talk.
3. **Identity** — artist + title resolvable against MusicBrainz, ISRC/MBID a bonus.
4. **Human-chosen adjacency**, not autoplay.
5. **Pre-2022 repertoire**, because AcousticBrainz froze then; modern pop/hip-hop/electronic
   measures 0.6–1.3 usable transitions per 100 plays.
6. **No paid API or login**, and terms that do not forbid the dataset.

"Verified" below means an old-date URL returned real track rows, not just HTTP 200.

## Ranked shortlist

| # | source | area | verified depth | gap signal | effort | verdict |
|---|---|---|---|---|---|---|
| 1 | **WRTI** (Temple, Philadelphia) | jazz | 2016-06-01 | exact UTC start + duration | config only | pursue |
| 2 | **WEMU** (Eastern Michigan) | jazz/blues | 2015-06-01 | exact UTC start + duration | config only | pursue |
| 3 | **KSDS "Jazz88"** (San Diego) | jazz/blues | 2009-06-01 | clock times, hourly blocks | new parser | pursue |
| 4 | **Sveriges Radio P2** | classical/jazz/world | 2009-06-01 | exact UTC start/stop | new module | pursue, licence question |
| 5 | **WREK 91.1** (Georgia Tech) | freeform | 2024-07-26 (depth unknown) | clock times | new parser | pursue after a depth probe |
| 6 | **WWOZ / WNCU / WDNA** | jazz/roots/gospel | 2016 (WWOZ) | clock times | Spinitron slug | cheap, rate-limited |
| 7 | **Triple R** (Melbourne) | eclectic | 2017-05-15 | none — order only | new parser | maybe |
| 8 | **ByteFM** (Germany) | eclectic | 2015-05-30 | none — order only | new parser | maybe |
| 9 | **Deutschlandfunk "Musikliste"** | jazz/classical | unverified (JS shell) | clock + duration (schema) | reverse-engineer | maybe, highest upside |
| 10 | **Mixcloud API** (dublab, Red Light, Radio Alhara) | mixes | 2010s via offsets | none — prose tracklists | heavy parsing | defer |
| 11 | **Radio One 91FM** (Dunedin) | jazz/soul/world | ~2023 | none | new parser | defer (shallow) |
| 12 | **Concertzender** (NL) | classical/world | 2015-03-08 | prose, no date route | heavy | reject for now |

## 1–2. WRTI and WEMU — two Cadence channels, no new code

Cadence is already ingested (`sources/cadence.py`); these are two more channel ids:

```
cadence.nprstations.org/api/cadence/widget/de0b00b0-4f64-4461-a573-86fd4aa6dcc1/day?date=2018-06-01&format=json   # WRTI
cadence.nprstations.org/api/cadence/widget/9ba24df4-fff9-4ee9-9d56-0bcf589f68ee/day?date=2015-06-01&format=json   # WEMU
```

Re-checked here: WRTI returns 4 episodes / **220 songs** for 2018-06-01
(`{"title": "Bemsha Swing", "artist": ["Thelonious Monk"], "album": "Brilliant Corners",
"duration": 464240}`), WEMU 6 episodes / **228 songs** for 2015-06-01. Both carry
`start`/`end` with UTC and real durations, so `gap_next` is exact rather than start-to-start.

Two gotchas:

- **WEMU logs artist and title swapped**: `title: "CANNONBALL ADDERLEY"`,
  `artist: ["WALTZ FOR DEBBY"]`. Either swap them for that station or drop it.
- WEMU also logs station IDs as songs (`artist: "A WORLD OF JAZZ", title: "AC"`), which is
  free talk/ID markers — useful for cutting runs, or noise to filter.
- WCLK is on the platform but returns **0 songs** on every date (same failure as KNKX).

## 3. KSDS Jazz88 — a genuinely new platform

```
https://www.jazz88.org/playlist/2015/06/01/   200, 209 rows
https://www.jazz88.org/playlist/2009/06/01/   200, 104 rows (re-checked)
```

Path-based dates, so a backfill is a date loop. Rows are `time | artist | title | album`,
no durations, but the page is segmented into hourly blocks — natural cut points, and
`gap_next` is start-to-start like WXYC. Repertoire is pure jazz/blues over 17 years.
robots.txt allows `/playlist/` (it disallows `/playlistarchive/` and `/ontheair/`).
Effort is a custom HTML parser: two template generations, uppercase `<TD>`, entity-encoded
quotes.

## 4. Sveriges Radio P2 — best structured source, one policy question

```
https://api.sr.se/api/v2/playlists/getplaylistbychannelid?id=163&startdatetime=2015-06-01&format=json&size=100
```

Returns a full broadcast day per call (P2 = 163), verified back to **2009-06-01**, with
`title`, `artist` (performers), **`composer` as a separate field**, and `starttimeutc` /
`stoptimeutc` in ms. That separation is exactly what BBC Radio 3 and ABC Classic lacked —
composer-as-artist is what capped those attempts at 19 % and 0 %.

**Policy question, not a technical one:** `api.sr.se/robots.txt` opts out of AI training and
text/data mining (Art. 4 DSM) and names ClaudeBot/GPTBot/DeepSeekBot while leaving `*`
otherwise open. Whether a derived ranking dataset counts as TDM is the owner's call.

## 5. WREK 91.1 — best freeform sequence found, depth unknown

```
https://old.wrek.org/playlist/index79c3.html?timestamp=1722035807   2024-07-26, 234 rows
```

Fields are the richest of any candidate: `time | title | artist | album | Format | label`,
where `Format` is the station's own genre bucket (`RRR-Rock`, `RRR-Reggae`, `Electronic`).
Sample day: Augustus Pablo, King Tubby, Celia Cruz, Abida Parveen, Gamelan of Central Java,
Amara Touré — pre-2022 world/reggae/rock, exactly the target.

Catch: the date form is ignored; only the observed `timestamp=` keys work, so depth has to be
established by walking "previous day" links (bounded, ~30 hops) or by finding the frozen
site's index. robots.txt not yet checked — do that before any crawl.

## 6. WWOZ, WNCU, WDNA — Spinitron slugs

WWOZ is served by Spinitron (its playlist pages carry the Spinitron footer and URL shape),
which explains the 2.46–4.04/100 we measured earlier. Adding slugs is free, but Spinitron's
robots asks for **1 request / 10 s** and we have already tripped its rate limiter, so this is
a slow backfill, not a config change to run today.

## 7–12. The rest

- **Triple R** (Melbourne): ordered playlists verified on 2017-05-15, episode ids map to
  dates, no timestamps, talk shows are noise.
- **ByteFM**: verified 2015, licence-clean (`Crawl-delay: 2`), but indie/electronic skew.
- **Deutschlandfunk**: ideal schema (`Sendezeit`, `Länge`, `Komponist*in`, `Dirigent*in`),
  but the page is a JS shell — needs one devtools session to find the GraphQL call.
- **Mixcloud**: deep and free (`offset 5000` ≈ 2024), but `sections` (chapter timestamps) come
  back empty, so tracklists are prose in `description`.
- **Radio One 91FM**: best per-track metadata (year/genre/country), depth looks capped ~2023.
- **Concertzender**: excellent repertoire, but album-level prose and no date route.

## Rejected on evidence

| source | why |
|---|---|
| **FIP / France Musique** | robots.txt forbids scraping, datasets, TDM and agentic use outright |
| **radio eins (rbb)** | 403 at Akamai for programmatic access |
| **FM4 / ORF** | no date endpoint; `/api` disallowed; repertoire is DnB/house/rap |
| **KKJZ** | date search returns "0 records" for 2015, 2019 and 2026 |
| **KUVO / KMHD** | SPA with no date param / 7-day selector |
| **WCLK** | Cadence channel returns 0 songs on every date |
| **WUMB** | archive ≲1.5 years despite perfect repertoire |
| **KDHX** | playlists withdrawn (410 Gone) |
| **WDVX, KSPC, Folk Alley, Ibero 90.9, Kaya 959, Rinse FM** | now-playing only |
| **WCBN, KBCS, KFAI** | Cloudflare 403 |
| **WERU** | JS challenge |
| **KZSU Zookeeper** | Cloudflare Turnstile; right system, needs a browser once |
| **Gladys Palmera** | 403 without referer; programme pages carry no dates or tracklists |
| **PBS 106.7** | weekly charts, no dated logs |

## Suggested order of work

1. **WRTI + WEMU**: two channel ids in `sources/cadence.py`, plus the WEMU artist/title
   swap. A day of crawl each, exact gaps, jazz/blues.
2. **KSDS**: one parser, 17 years, jazz/blues, hourly cut points.
3. **WREK depth probe**, then decide: if the frozen archive reaches the 2010s it is the best
   freeform source available; if it stops in 2024 it is a 2-year slice.
4. Only then consider the policy-gated ones (SR P2, DLF) and the prose-parsing ones
   (Mixcloud, Concertzender).
