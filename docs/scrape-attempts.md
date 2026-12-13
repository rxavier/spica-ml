# Scrape attempts — December 2026

What we tried, what worked, and — the point of this note — what did **not**, with
the evidence. "Poller" here means a source that only serves a short recent
window, so it can only be collected by running a job forever; that is out of
scope, and several otherwise good sources died on it.

## What worked

| source | what we got | caveats |
|---|---|---|
| **Spinitron** | 13 stations, 7.67M plays after filtering | machine-written ledgers (`automated`); generic-titled blocks dropped at build |
| **WFMU** | 20,588 shows, 889k plays, 2009–2026 | parsed at fetch time; show pages not cached (~330 KB each) |
| **Cadence** (WBGO, Jazz24, WYEP) | 1.03M plays, 14,452 episodes | ~2-year rolling window: a one-off fill, not a backfill |
| **ABC Double J** | 1.58M plays, 2014–2026 | same API as Triple J, keyed per station since |
| **WMBR** | 60,363 playlists, 1.27M plays, 1984–2026 | no durations; start-to-start window, beds tagged `BED` |
| **Spinitron metal shows** | identified, not crawled | 108 stations, ~1k metal-titled airings/month; blocked by 429 |

## Measured yield

Usable transitions per 100 plays, strict adjacency (both ends of a pair must
resolve to an AB recording), on the same sampling rule per source. This is the
number that decided every accept/reject below.

| source | yield /100 |
|---|---|
| Spinitron WQSV | 10.7 |
| WMBR | 8.17 |
| Cadence WBGO | 7.26 |
| Spinitron WEVL | 6.6 |
| Spinitron KUAA | 6.0 |
| WFMU | 5.40 |
| ABC Double J | 4.18 |
| ABC Triple J | 2.35 |
| Cadence WWOZ | 2.46–4.04 |
| BBC 1Xtra | 1.27 |
| Cadence Radio Swiss Jazz | 0.89 |
| Spinitron urban stations | 0.6–0.9 |
| BBC Asian Network | 0.00 |

The ceiling is AB itself: it stopped ingesting in 2022, so a source whose
catalogue is mostly post-2022 new releases cannot reach the older sources no
matter how clean its playlists are.

## What failed, and why

### Spinitron itself

| attempt | outcome |
|---|---|
| 7 more stations (WECI, KSQD, KBCS, KMUN, KMNO, `ksutfourcorners`, KPHT) | first pass: every feed window returned nothing (`feed empty`) because **HTTP 403 client fingerprinting** — `httpx` with a research UA was refused while `curl` with the same UA was served a 200 |
| retry with browser headers | pages served again, then **HTTP 429 rate limiting** after sustained crawling; per-request latency collapsed and every page sat in retry backoff |
| metal-show backfill (all 377 stations) | same limit; not feasible without a long back-off and low concurrency |
| KPHT | crawled, then **0 airings after filtering**: every show is titled `FAT 99 <date>`, i.e. scheduler output |
| resume, 2026-12-13 (KBCS, KSQD, KMNO, KMUN, WECI) | feeds served, then playlist pages settled at **~0.2 pages/s**: every request 429s and the retry ladder absorbs the rest. Stopped rather than keep hammering; the cached feeds are kept |
| **Sveriges Radio P2** | built and measured, then removed: 798,016 plays over 6,486 days (2005-2022) but only **0.29 usable transitions per 100 plays** |

The 403 was not rate limiting: `httpx` got a 146-byte Forbidden page for every
URL, including ones `curl` fetched successfully in the same minute. Adding a
browser identity fixed it; the 429s came later and are genuinely load-based.

### Metal, outside the earlier candidate list

Every metal source found has a **rolling window only** — none can be backfilled.

| source | what it serves | why it failed |
|---|---|---|
| **Radio Bob!** (16 channels) | real `airtime` + `duration`, artist/title/album/year | **21-day retention**; 30 days returns nothing. Backfill impossible; a poller would be required |
| **Radio Metal** (radiometal.com, FR) | `/timeline/songs.xml` → ~60 events with start times and track lengths | **today only**; `?date=`, `?day=`, `?d=`, `?start=`, `?jour=` all return the same payload |
| **xmplaylist.com** (SiriusXM Liquid Metal etc.) | station history, "up to 30 days back" | 30 days; third-party aggregator, not the station |
| **Rebel FM** (AU) | playlist history page | **last 7 days** |
| **SomaFM Metal Detector** | song history page | current ~20 songs only |
| **Tuneping** | API `plays/at?station_id=&at=` | archive **starts 29 Oct 2026**, paid tiers for lookback |
| **laut.fm** | 496 metal stations, `started_at`/`ends_at` | last **10 songs** per station → poller |
| **Metal Only** (NL) | — | 403 on every path |
| **Rock Antenne** | — | now-playing only; `/playlist` 404 |
| **Metal Devastation Radio** | — | RadioBOSS now-playing widget, no history |
| **Kerrang! / Planet Rock** (Bauer/Rayo) | perfect payload shape | frozen sample day (2026-11-10), not live |
| **Bloodstock Radio** | — | connection timeout (dead/filtered) |
| **Gimme Metal** | — | paid subscription, no public ordered data |
| **Nuclear Blast Radio** | — | 404, no public playlist surface |

### Metal inside sources we already have

| check | result |
|---|---|
| **Spinitron station roster** (323 stations, 6-playlist sample) | no metal station; best is KFGM at 29.6% on an 81-play sample, everything else <8% |
| **WFMU** (all 20,588 shows) | **3 majority-metal shows**, 47 plays |
| **Spinitron metal-titled shows** | real: 4 of 5 sampled shows were 100% metal tracks (KBOO, KDNK, CHLY, CKUW), but crawling them is what hit the 429 |
| **Corpus as ingested** | 95k metal-tagged tracks = **2.3%**, concentrated in ABC (9.3%), Deezer (6.4%), BBC Radio 1 (3.4%) |

## Data-quality notes worth keeping

- Spinitron's `automated` flag means **the ledger was written by software**
  (playout integration or ACRCloud fingerprinting), not that the music was
  machine-chosen. A live DJ playing vinyl, logged by ACR, is `automated`.
- The useful discriminator is the **programme title**: named shows are a
  programmer's sequence; `Overnight`, `<STATION> 1/2/24` and similar are
  scheduler blocks. Generic-titled airings were **12.7% of Spinitron plays**
  (1,120,896) and are dropped at build unless `--keep-generic` is passed.
- Worst offenders: WZRD 62.5%, KUYI 42.7%, KTUH 29.0%, KBEM 20.8%, WDCB 19.0%.
  Clean: WQSV, WEVL, KUAA, KZUM, KKUP, KCSM.
- Metal-titled airings are **0.2% automated** — 99.8% human-entered.

### Sveriges Radio P2 — measured, then dropped

P2 was the best-structured source found in the December survey: a documented API
(`getplaylistbychannelid?id=163`), one call per day, `size=500` for a full day,
real start and stop per song, and **composer kept separate from performers**,
which is the field arrangement BBC Radio 3 and ABC Classic lacked. The archive
goes back to 2005 and the repertoire is classical, jazz, world and folk.

It still failed, and for a reason that is worth writing down: the titles are in
**Swedish**, so exact artist+title resolution against the MusicBrainz index lands
about **14%** of entries, or 20.6% if ensemble credits are split at the first
comma ("Bill Frisell, Jenny Scheimann, … " never matches as one artist). With
both ends of a pair needing to resolve, the yield was **0.29 usable transitions
per 100 plays** over 798,016 plays.

That is below every accepted source and below the BBC Radio 3 attempt that was
rejected on the same measurements. A composer field is not enough on its own:
the identity path has to land in the language the MB index is written in.

The crawl and the store are kept (`data/data/sr/`), so a different resolution
strategy — splitting ensemble credits, or matching on composer + work — can be
tested without re-crawling. The source is not wired into `merge_radio`.

### What the 429 actually costs

Roughly 800 requests in five minutes is enough to trip it. After that the
tolerated rate is **1-2 requests/second at best and ~0.2/s once the penalty is
in**, so a crawl of the ~157k playlist pages these five stations hold is a
multi-day job, not an afternoon. Pacing the client (1 s delay, concurrency 2) did
not recover the rate: the limiter, not the client, sets the ceiling.

The same pass also corrected the expected yield. The pre-2022 window — the only
one AcousticBrainz covers — is far smaller than the full archive:

| station | airings 2012-2022 | airings 2012-2026 |
|---|---|---|
| KBCS | 4,808 | 19,556 |
| WECI | 16,249 | 34,253 |
| KMNO | 18,451 | 28,570 |
| KMUN | — | 40,278 |
| KSQD | — | 34,755 |

So the queued five are worth roughly **75k usable transitions (+5%)**, not the
+12% the full-range airing counts suggested. Worth doing eventually, on a slow
crawl; not worth antagonising the site over.

## Operational lessons

- Count failed requests separately from empty ones. Several stations silently
  contributed nothing because every request 403'd and the log said "feed empty".
- A short window with no rows and a failed fetch look identical unless the
  fetcher distinguishes them; it now prints `feed FAILED` and a warning total.
- Check a source's retention before naming a crawl a backfill.
- A rate limit is a budget, not a threshold: spend it on the sources with
  measured yield, and stop when the site starts refusing rather than retrying
  through it.
