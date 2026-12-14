"""NPR Cadence station playlists.

Cadence is the playlist platform behind WBGO, Jazz24, KUTX and WYEP. Each
station-day answers with its programmes and the songs in them, ordered, with a
UTC start, an end and a duration per song — so `gap_next` is a real silence
between one track and the next, exactly as for BBC.

    /api/cadence/widget/<channel>/day?date=YYYY-MM-DD&format=json

Two quirks matter:

* `?date=` silently falls back to *today* when the station has no data for the
  requested day. Every payload is therefore checked against the requested date,
  and a mismatch is treated as "no data", not stored as that day.
* The platform is uniform, the station is not: KNKX answers with empty episodes
  for every date. Only stations confirmed to return songs are listed.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import time

import httpx

from data.common import config

from . import cadence_store

API = "https://cadence.nprstations.org/api/cadence/widget"
UA = "spica-transitions/0.1 (local research)"
CONCURRENCY = 8
# station code -> channelId; confirmed to return songs (KNKX is empty).
CHANNELS = {
    "wbgo": "cdfdb56e-fb92-4c34-adbc-3797f96e98b0",
    "jazz24": "bb30d893-0fce-4f2a-aa51-f73eb2cdd8c7",
    "kutx": "b90e054f-2565-42b1-aff5-c744bc8fc70d",
    "wyep": "d969d497-6e65-4dba-9da9-637bb8006c44",
    # jazz/blues services that log years of history, not just the current week
    "wrti": "de0b00b0-4f64-4461-a573-86fd4aa6dcc1",  # Temple, Philadelphia; 2016-
    "wemu": "9ba24df4-fff9-4ee9-9d56-0bcf589f68ee",  # Eastern Michigan; 2015-
    # found by scanning station homepages for embedded widgets; every one of
    # these answers with songs for 2015 and 2018 (docs/source-candidates)
    "wshu": "37a7fa28-9659-43db-8fe1-eae9b5131cbd",  # Fairfield, CT
    "wcrb": "3adfc9d0-293b-4f41-80b5-a6e9a1c71385",  # classical, Boston
    "wmht": "451a5db3-f041-4c95-a3d9-61a578554a18",  # Schenectady
    "krcb": "5378fb4d-b5da-4d80-8b23-6ceb80893a47",  # Sonoma County
    "wqcs": "5cddac75-ef01-4b3d-815a-2d8fc4c884f6",  # Fort Pierce, FL
    "wwfm": "7166b306-5099-4edc-b32d-a802fce6df6a",  # classical, New Jersey
    "wwfm2": "a55c7c43-47e2-4dc7-9c90-d29c5f412afa",  # its second channel
    "ksut": "998e6eb0-9477-43be-8fdf-23747c24c676",  # Ignacio, CO
    "wosu": "af9cfef1-5665-436c-bec6-8c51aae723fa",  # Columbus
    "weaa": "e23d5845-31ae-4e8e-a8c6-c3ab0c8a5023",  # Baltimore, jazz
    "kpr": "095f889c-aa70-42a1-b6f8-75a8ae7c6f4f",  # Kansas Public Radio
    "wdet": "c0d9f888-2620-47e3-a460-e71f66d96e4c",  # Detroit
    # second sweep (jazz/classical/college/eclectic/folk/blues tags)
    "thenorth": "830c486c-cf94-480d-891f-83dc080be8da",  # The North 103.3, Duluth
    "kpbs": "827b89fe-59ec-4651-bf04-c8a1b9a46472",  # San Diego
    "wuft": "88498255-ca17-4820-959e-4af401694876",  # Gainesville
    "wysu": "42d00bbb-88e3-4651-9000-fd7b339126ed",  # Youngstown
    "wysu2": "0fdb8884-c0ea-45f3-ba6e-1167a7e722d1",  # its second channel
    "wrti2": "9064fc5b-5e49-461c-ba7a-046a3c4feb39",  # WRTI classical
    "kbia": "e1347a96-1308-4b70-be87-eaa86b0a5e16",  # Missouri
    "kbia2": "fb462696-99c1-4b72-8fdd-ecdb2494bae8",  # its second channel
}
# No station needs its fields swapped: WEMU's own shows and PubJazz log normally,
# and the only inverted feed here is the Jazz 24 relay, which is skipped below
# (its rows put the performer in `title`, which is why it is skipped rather than
# merged).
SWAPPED: set[str] = set()
# Programmes to ignore per station. WEMU relays Jazz24 overnight and at weekends,
# and jazz24 is already a station of its own here: keeping the relay would store
# the same sequences twice under two names.
SKIP_PROGRAMS = {
    "wemu": {"Jazz 24", "Jazz24"},
    # Syndicated programmes air on several stations. Keep the copy with the
    # fullest archive (thenorth) and drop the rest, so one sequence is not
    # counted three or four times under different station names.
    "ksut": {"World Cafe", "Undercurrents"},
    "krcb": {"World Cafe", "UnderCurrents"},
    "kutx": {"World Cafe"},
}


def _dates(start: str, end: str):
    d, stop = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while d <= stop:
        yield d
        d += dt.timedelta(days=1)


async def _get(client: httpx.AsyncClient, url: str) -> str | None:
    for attempt in range(4):
        try:
            r = await client.get(url)
            if r.status_code == 404:
                return None
            if r.status_code == 429 or r.status_code >= 500:
                await asyncio.sleep(min(30, 2**attempt))
                continue
            r.raise_for_status()
            return r.text
        except Exception:
            if attempt == 3:
                return None
            await asyncio.sleep(min(30, 2**attempt))
    return None


async def _pool(items, fn, concurrency: int):
    it = iter(items)

    async def worker():
        for x in it:
            await fn(x)

    await asyncio.gather(*(worker() for _ in range(concurrency)))


def _payload_date(body: str) -> str | None:
    """The date the payload says it covers, or None when it has no episodes."""
    try:
        doc = json.loads(body)
    except ValueError:
        return None
    for item in doc.get("episodes") or []:
        start = ((item.get("episode") or {}).get("start") or {}).get("utc") or ""
        if start:
            return start[:10]
    return None


async def fetch(
    start: str, end: str, concurrency: int = CONCURRENCY, channels: dict[str, str] | None = None
) -> None:
    channels = channels or CHANNELS
    conn = cadence_store.connect()
    done = {(r[0], r[1]) for r in conn.execute("select channel, airdate from days")}
    today = dt.date.today().isoformat()
    todo = [
        (code, d.isoformat())
        for code in channels
        for d in _dates(start, end)
        if (code, d.isoformat()) not in done and d.isoformat() < today
    ]
    print(f"days to fetch: {len(todo):,} (cached: {len(done):,})", flush=True)

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:
        seen = [0]

        async def one(item):
            code, airdate = item
            body = await _get(client, f"{API}/{channels[code]}/day?date={airdate}&format=json")
            if body is not None:
                payload_date = _payload_date(body)
                # Fallback to today, or a genuinely empty day: record it as empty
                # only for a past date, so a live day is retried later.
                if payload_date != airdate:
                    body = '{"episodes": []}' if airdate < today else None
                if body is not None:
                    with conn:
                        conn.execute(
                            "insert or replace into days values (?,?,?,?)",
                            (code, airdate, int(time.time()), body),
                        )
            seen[0] += 1
            if seen[0] % 500 == 0:
                print(f"  days {seen[0]:,}/{len(todo):,}", flush=True)

        await _pool(todo, one, concurrency)
    conn.close()
    print("done", flush=True)


def _artist(song: dict) -> str:
    artists = [a for a in (song.get("artist") or []) if a]
    if not artists:
        return ""
    return artists[0] if len(artists) == 1 else " & ".join(artists)


def _epoch(stamp: str | None) -> int | None:
    if not stamp:
        return None
    try:
        return int(dt.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp())
    except ValueError:
        return None


def _episode_rows(code: str, airdate: str, episode: dict) -> list[dict]:
    if (episode.get("programName") or "") in SKIP_PROGRAMS.get(code, ()):
        return []
    songs = episode.get("songs") or []
    parsed = []
    swap = code in SWAPPED
    for song in songs:
        if swap:
            artist, title = (song.get("title") or "").strip(), _artist(song)
        else:
            artist, title = _artist(song), (song.get("title") or "").strip()
        if not artist or not title:
            continue
        start = (song.get("start") or {}).get("utc")
        end = (song.get("end") or {}).get("utc")
        offset, finish = _epoch(start), _epoch(end)
        if offset is None:
            continue
        duration = song.get("duration")
        duration = int(duration / 1000) if duration else (finish - offset if finish else None)
        parsed.append(
            {
                "offset": offset,
                "duration": duration,
                "artist": artist,
                "title": title,
                "album": song.get("album") or None,
            }
        )
    parsed.sort(key=lambda r: r["offset"])
    rows = []
    for i, r in enumerate(parsed):
        nxt = parsed[i + 1] if i + 1 < len(parsed) else None
        gap = None
        if nxt is not None and r["duration"] is not None:
            gap = nxt["offset"] - (r["offset"] + r["duration"])
        rows.append(
            {
                "station": code,
                "airdate": airdate,
                "pid": episode.get("episodeId") or "",
                "programme": episode.get("programName") or None,
                "position": i,
                "offset": r["offset"],
                "duration": r["duration"],
                "gap_next": gap,
                "artist": r["artist"],
                "title": r["title"],
                "album": r["album"],
                "release_year": None,
                "station_tags": [],
                "artist_mbid": None,
                "isrc": None,
            }
        )
    return rows


def _write(rows: list[dict]) -> None:
    import polars as pl

    out = config.CADENCE_DIR / "plays.parquet"
    if not rows:
        print("no plays cached yet")
        return
    df = pl.DataFrame(rows, infer_schema_length=None).sort(
        ["station", "airdate", "pid", "position"]
    )
    df.write_parquet(out)
    print(
        f"wrote {out}: {df.height:,} plays over {df['pid'].n_unique():,} episodes "
        f"and {df['airdate'].n_unique():,} days",
        flush=True,
    )


def build() -> None:
    import polars as pl

    conn = cadence_store.connect()
    if conn.execute("select count(*) from plays").fetchone()[0]:
        keys = (
            "station",
            "airdate",
            "pid",
            "programme",
            "position",
            "offset",
            "duration",
            "gap_next",
            "artist",
            "title",
            "album",
            "release_year",
            "station_tags",
            "artist_mbid",
            "isrc",
        )
        # Stream the compacted rows out in parts: at eighteen stations this is
        # 5.7M plays, and materialising them as dicts costs more memory than the
        # box has.
        cur = conn.execute(
            "select channel, airdate, episode_id, programme, position, offset, duration, "
            "gap_next, artist, title, album, release_year, null, null, null "
            "from plays order by channel, airdate, episode_id, position"
        )
        parts, n = [], 0
        while True:
            batch = cur.fetchmany(100_000)
            if not batch:
                break
            part = config.CADENCE_DIR / f"part-{n:04d}.parquet"
            pl.DataFrame(
                [dict(zip(keys, r)) for r in batch], infer_schema_length=None
            ).write_parquet(part)
            parts.append(part)
            n += 1
        conn.close()
        if not parts:
            print("no plays cached yet")
            return
        out = config.CADENCE_DIR / "plays.parquet"
        pl.scan_parquet([str(p) for p in parts]).sort(
            ["station", "airdate", "pid", "position"]
        ).sink_parquet(out)
        for p in parts:
            p.unlink()
        df = pl.read_parquet(out)
        print(
            f"wrote {out}: {df.height:,} plays over {df['pid'].n_unique():,} episodes "
            f"and {df['airdate'].n_unique():,} days",
            flush=True,
        )
        return

    parts, buf, n = [], [], 0
    for code, airdate, body in conn.execute("select channel, airdate, body from days"):
        try:
            doc = json.loads(body)
        except ValueError:
            continue
        for item in doc.get("episodes") or []:
            episode = item.get("episode") or {}
            rows = _episode_rows(code, airdate, episode)
            buf.extend(rows)
            if len(buf) >= 100_000:
                part = config.CADENCE_DIR / f"part-{n:04d}.parquet"
                pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
                parts.append(part)
                n += 1
                buf = []
    conn.close()
    if buf:
        part = config.CADENCE_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)
    if not parts:
        print("no days cached yet")
        return
    out = config.CADENCE_DIR / "plays.parquet"
    pl.scan_parquet([str(p) for p in parts]).sort(
        ["station", "airdate", "pid", "position"]
    ).sink_parquet(out)
    for p in parts:
        p.unlink()
    df = pl.read_parquet(out)
    print(
        f"wrote {out}: {df.height:,} plays over {df['pid'].n_unique():,} episodes "
        f"and {df['airdate'].n_unique():,} days",
        flush=True,
    )

    from data.transitions.sources.resolve import finalize

    finalize(out)


def compact(channels: tuple[str, ...] = ()) -> None:
    conn = cadence_store.connect()
    if not channels and conn.execute("select count(*) from plays").fetchone()[0]:
        print("already compacted")
        conn.close()
        return
    where = "where body != ''"
    params: tuple = ()
    if channels:
        where += f" and channel in ({','.join('?' * len(channels))})"
        params = channels
    buf = []
    for code, airdate, body in conn.execute(
        f"select channel, airdate, body from days {where}", params
    ):
        try:
            doc = json.loads(body)
        except ValueError:
            continue
        for item in doc.get("episodes") or []:
            for row in _episode_rows(code, airdate, item.get("episode") or {}):
                buf.append(
                    (
                        row["station"],
                        row["airdate"],
                        row["pid"],
                        row["programme"],
                        row["position"],
                        row["offset"],
                        row["duration"],
                        row["gap_next"],
                        row["artist"],
                        row["title"],
                        row["album"],
                        row["release_year"],
                    )
                )
            if len(buf) >= 50_000:
                with conn:
                    conn.executemany(
                        "insert or replace into plays values (?,?,?,?,?,?,?,?,?,?,?,?)", buf
                    )
                buf = []
    if buf:
        with conn:
            conn.executemany("insert or replace into plays values (?,?,?,?,?,?,?,?,?,?,?,?)", buf)
    print("clearing bodies", flush=True)
    with conn:
        if channels:
            conn.execute(
                f"update days set body='' where channel in ({','.join('?' * len(channels))})",
                channels,
            )
        else:
            conn.execute("update days set body=''")
    conn.execute("VACUUM")
    conn.close()
    print("done", flush=True)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="NPR Cadence station playlists.")
    ap.add_argument("step", choices=["fetch", "build", "compact"])
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2022-12-31")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--stations", default="", help="comma-separated codes, default all")
    args = ap.parse_args()
    if args.step == "fetch":
        channels = (
            {c: CHANNELS[c] for c in args.stations.split(",") if c} if args.stations else None
        )
        asyncio.run(fetch(args.start, args.end, args.concurrency, channels))
    elif args.step == "compact":
        compact(tuple(c for c in args.stations.split(",") if c))
    else:
        build()


if __name__ == "__main__":
    main()
