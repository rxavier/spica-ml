"""WFMU: US freeform radio, 2017 onward, with archive-offset timestamps.

WFMU (and its three streams: Give the Drummer Radio, Sheena's Jungle Room,
Rock'n'Soul Ichiban) is the deepest avant/psych/kraut/experimental archive in
the directory. Four levels, all server-rendered:

    /playlists                        ~586 program aliases
    /playlists/<ALIAS>                that program's year links
    /playlists/<ALIAS><YEAR>          that year's show ids (2017+ only)
    /playlists/shows/<id>             the songs table

Each song row carries an **"Approx. start time"**: an offset into the archive
MP3 (`starttime=0:02:27`), so `gap_next` is start-to-start in seconds and long
gaps are DJ talk, which the assembled window then cuts. This is NTS semantics
with real gaps, and unlike WXYC it needs no duration field.

Two row classes are not foreground tracks and are dropped:

- `Music behind DJ: <artist>` — beds and talk-over music, WFMU's own tagging
  (the WMBR `BED` / WXYC `entry_type` equivalent)
- rows with no artist or no title

A show with no archive MP3 has no offsets at all; its rows are still kept, in
order, with gap 0. Such runs are order-only, exactly like WMBR before 2000.

Show pages are parsed at fetch time and not cached: each is ~330 KB and the
archive is a few hundred thousand shows.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import html
import re
import time

import httpx
import polars as pl

from data.common import config

from . import wfmu_store

BASE = "https://wfmu.org"
UA = "spica-transitions/0.1 (local research)"
CONCURRENCY = 24
FIRST_YEAR = 2017
ALIAS = re.compile(r'href="(/playlists/([A-Za-z0-9]+))"')
YEAR_LINK = re.compile(r'href="/playlists/([A-Za-z0-9]+?)(20\d\d)"')
SHOW_ID = re.compile(r"/playlists/shows/(\d+)")
HEADER_DATE = re.compile(
    r"(January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+(\d{1,2}),\s+(20\d\d)"
)
TR = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S)
OFFSET = re.compile(r"starttime=(\d+):(\d\d):(\d\d)")
BED = re.compile(r"^\s*Music behind DJ", re.I)


async def _get(client: httpx.AsyncClient, url: str) -> str | None:
    for attempt in range(4):
        try:
            r = await client.get(url)
            if r.status_code == 404:
                return None
            if r.status_code in (403, 429) or r.status_code >= 500:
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


def _cell(row: str, cls: str) -> str:
    m = re.search(r'<td class="song ' + cls + r'">(.*?)</td>', row, re.S)
    if not m:
        return ""
    t = re.sub(r"<[^>]+>", " ", m.group(1))
    return re.sub(r"\s+", " ", html.unescape(t).replace("\xa0", " ")).strip()


def _title(row: str) -> str:
    m = re.search(r'<td class="song col_song_title">\s*<font[^>]*>(.*?)</font>', row, re.S)
    if not m:
        return ""
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m.group(1)))).strip()


def _year(s: str) -> int | None:
    m = re.search(r"(19|20)\d\d", s or "")
    return int(m.group(0)) if m else None


def parse_show(show_id: str, body: str) -> tuple[str | None, str, list[dict]]:
    """(airdate, programme, rows) for one show page."""
    head = body[:80_000]
    m = HEADER_DATE.search(head)
    if not m:
        return None, "", []
    month = dt.datetime.strptime(m.group(1), "%B").month
    airdate = dt.date(int(m.group(3)), month, int(m.group(2))).isoformat()
    programme = ""
    t = re.search(r"<h1[^>]*>(.*?)</h1>", head, re.S)
    if t:
        programme = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", t.group(1)))).strip()

    rows = []
    for chunk in TR.findall(body):
        if "col_artist" in chunk:
            # current template: named cells
            artist = _cell(chunk, "col_artist")
            title = _title(chunk) or _cell(chunk, "col_song_title")
            album = _cell(chunk, "col_album_title") or None
            year = _year(_cell(chunk, "col_year"))
            comments = _cell(chunk, "col_comments") or None
        else:
            # older template: <td class="song"> in document order,
            # artist, title, album, label, year, format, comments, image, time
            cells = []
            for c in re.findall(r"<td[^>]*>(.*?)</td>", chunk, re.S):
                if "starttime=" in c:
                    continue
                t = re.sub(r"<[^>]+>", " ", c)
                t = re.sub(r"\s+", " ", html.unescape(t).replace("\xa0", " ")).strip()
                if t:
                    cells.append(t)
            if len(cells) < 2:
                continue
            artist, title = cells[0], cells[1]
            album = cells[2] if len(cells) > 2 else None
            year = next((y for y in (_year(t) for t in cells[2:7]) if y), None)
            comments = cells[6] if len(cells) > 6 else None
        if not artist or not title or BED.match(artist):
            continue
        if artist.lower().startswith("artist") and title.lower().startswith("track"):
            continue  # header row
        off = OFFSET.search(chunk)
        rows.append(
            {
                "offset": int(off.group(1)) * 3600 + int(off.group(2)) * 60 + int(off.group(3))
                if off
                else None,
                "artist": artist,
                "title": title,
                "album": album,
                "release_year": year,
                "comments": comments,
            }
        )
    # A show with no archive MP3 has no offsets at all: the order is still a real
    # sequence, so it is kept with gap 0 (the WMBR pre-2000 / NTS-older case).
    for a, b in zip(rows, rows[1:]):
        a["gap_next"] = (
            b["offset"] - a["offset"] if a["offset"] is not None and b["offset"] is not None else 0
        )
    if rows:
        rows[-1]["gap_next"] = None
    return airdate, programme, rows


async def fetch(
    start_year: int = FIRST_YEAR,
    end_year: int | None = None,
    concurrency: int = CONCURRENCY,
    limit: int | None = None,
) -> None:
    end_year = end_year or dt.date.today().year
    conn = wfmu_store.connect()
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:
        body = await _get(client, f"{BASE}/playlists")
        if not body:
            print("index fetch failed", flush=True)
            conn.close()
            return
        with conn:
            conn.execute(
                "insert or replace into aliases values (?,?,?)", ("*", int(time.time()), body)
            )
        aliases = sorted({m[1] for m in ALIAS.findall(body)})
        print(f"aliases: {len(aliases):,}", flush=True)

        # 1. program pages -> year links and direct show listings. Most
        #    programs have no year pages anymore; their page lists every show
        #    directly, which is where the bulk of the archive lives.
        years: dict[str, list[str]] = {}
        wanted: dict[str, str] = {}
        for alias in aliases:
            cached = conn.execute(
                "select body from program_years where alias=? and year='' ", (alias,)
            ).fetchone()
            page = cached["body"] if cached else await _get(client, f"{BASE}/playlists/{alias}")
            if not page:
                continue
            if not cached:
                with conn:
                    conn.execute(
                        "insert or replace into program_years values (?,?,?,?)",
                        (alias, "", int(time.time()), page),
                    )
            for sid in SHOW_ID.findall(page):
                wanted.setdefault(sid, alias)
            ys = sorted({y for a, y in YEAR_LINK.findall(page) if a == alias})
            years[alias] = [y for y in ys if start_year <= int(y) <= end_year]
        print(f"programs with years in range: {len(years):,}", flush=True)

        # 2. year pages -> show ids (legacy programs)
        for alias, ys in years.items():
            for y in ys:
                key = (alias, y)
                cached = conn.execute(
                    "select body from program_years where alias=? and year=?", key
                ).fetchone()
                page = (
                    cached["body"] if cached else await _get(client, f"{BASE}/playlists/{alias}{y}")
                )
                if not page:
                    continue
                if not cached:
                    with conn:
                        conn.execute(
                            "insert or replace into program_years values (?,?,?,?)",
                            (alias, y, int(time.time()), page),
                        )
                for sid in set(SHOW_ID.findall(page)):
                    wanted.setdefault(sid, alias)
        print(f"show ids: {len(wanted):,}", flush=True)

        have = {r[0] for r in conn.execute("select show_id from shows")}
        todo = [
            (sid, a)
            for sid, a in sorted(wanted.items(), key=lambda x: int(x[0]))
            if sid not in have
        ]
        if limit:
            todo = todo[:limit]
        print(f"shows to fetch: {len(todo):,} (known {len(have):,})", flush=True)

        done = [0]
        empties = [0]

        async def one(item):
            sid, alias = item
            page = await _get(client, f"{BASE}/playlists/shows/{sid}")
            if page:
                airdate, programme, rows = parse_show(sid, page)
                if airdate:
                    with conn:
                        conn.executemany(
                            "insert or replace into plays values (?,?,?,?,?,?,?,?,?,?,?)",
                            [
                                (
                                    sid,
                                    i,
                                    airdate,
                                    programme,
                                    r["offset"],
                                    r["gap_next"],
                                    r["artist"],
                                    r["title"],
                                    r["album"],
                                    r["release_year"],
                                    r["comments"],
                                )
                                for i, r in enumerate(rows)
                            ],
                        )
                        conn.execute(
                            "insert or replace into shows values (?,?,?,?,?)",
                            (sid, alias, airdate, len(rows), int(time.time())),
                        )
                    if not rows:
                        empties[0] += 1
            done[0] += 1
            if done[0] % 500 == 0:
                print(f"  shows {done[0]:,}/{len(todo):,} empty {empties[0]:,}", flush=True)

        await _pool(todo, one, concurrency)
    conn.close()
    print(f"done: {done[0]:,} shows, {empties[0]:,} with no track rows", flush=True)


def build(memory_limit: str = "4GB", threads: int = 2, ab_concurrency: int = 8) -> None:
    """Write the parsed airplay log to wfmu/plays.parquet in bounded batches."""
    conn = wfmu_store.connect()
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
    out = config.WFMU_DIR / "plays.parquet"
    parts, buf, n = [], [], 0
    for row in conn.execute(
        "select 'wfmu', airdate, show_id, programme, position, offset, null, gap_next, "
        "artist, title, album, release_year, null, null, null "
        "from plays order by airdate, show_id, position"
    ):
        buf.append(dict(zip(keys, row)))
        if len(buf) >= 100_000:
            part = config.WFMU_DIR / f"part-{n:04d}.parquet"
            pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
            parts.append(part)
            buf, n = [], n + 1
    conn.close()
    if buf:
        part = config.WFMU_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)
    if not parts:
        print("no shows cached yet")
        return
    pl.scan_parquet([str(p) for p in parts]).sink_parquet(out)
    for p in parts:
        p.unlink()
    df = (
        pl.scan_parquet(out)
        .select(
            pl.len().alias("n"),
            pl.col("pid").n_unique().alias("shows"),
            pl.col("airdate").min().alias("first"),
            pl.col("airdate").max().alias("last"),
        )
        .collect()
    )
    print(
        f"wrote {out}: {df['n'][0]:,} plays over {df['shows'][0]:,} shows, "
        f"{df['first'][0]} .. {df['last'][0]}",
        flush=True,
    )

    from data.transitions.sources.resolve import finalize

    finalize(out, memory_limit, threads, ab_concurrency)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="WFMU freeform playlists.")
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--start-year", type=int, default=FIRST_YEAR)
    ap.add_argument("--end-year", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--memory-limit", default="4GB")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ab-concurrency", type=int, default=8)
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.start_year, args.end_year, args.concurrency, args.limit))
    else:
        build(args.memory_limit, args.threads, args.ab_concurrency)


if __name__ == "__main__":
    main()
