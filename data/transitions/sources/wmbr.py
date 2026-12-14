"""WMBR 88.1 FM (MIT) playlists from the TrackBlaster database.

WMBR's freeform programming is the closest thing the corpus has to a prog /
psych / space-rock / avant station, and TrackBlaster publishes the full archive
since 1984 as plain server-rendered HTML: one page per show episode, rows in
play order, and — from roughly 2000 — an absolute `fulltime` per track.

    index.php?page=N            -> 100 playlists per page, newest first
    playlist.php?id=<n>         -> one episode: showID, showstart/end, rows

There is no duration field, so `gap_next` is the interval between consecutive
*starts*, as for WXYC. Shows without timestamps keep their order and get gap 0,
the NTS "older episodes" case. TrackBlaster also tags rows in `Misc`; `BED`
means the track was played under the DJ talking, so it is dropped the way WXYC
drops non-track entry types.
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

from . import wmbr_store

BASE = "https://track-blaster.com/wmbr/"
UA = "spica-transitions/0.1 (local research)"
CONCURRENCY = 6
INDEX_PAGE = re.compile(r"playlist\.php\?id=(\d+)")
TOTAL_PAGES = re.compile(r"page \d+ of (\d+)")
META = re.compile(
    r'id="playlist_data"[^>]*showID="(\d+)"[^>]*showstart="([^"]*)"[^>]*showend="([^"]*)"'
)
PROGRAMME = re.compile(r'<div class="page-header"><h3>(.*?)</h3>', re.S)
ROW = re.compile(r'id="time\d+"\s+fulltime="([^"]*)"')
ARTIST = re.compile(r'col-Artist"><a[^>]*>(.*?)</a>', re.S)
TITLE = re.compile(r'col-Song"><a[^>]*>(.*?)</a>', re.S)
ALBUM = re.compile(r'col-Album"><a[^>]*>(.*?)</a>', re.S)
MISC = re.compile(r'col-Misc">(.*?)</div>', re.S)
RELEASE_YEAR = re.compile(r",\s*(\d{4})\)")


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
    """Run fn over items with a fixed number of workers, no batch barriers."""
    it = iter(items)

    async def worker():
        for x in it:
            await fn(x)

    await asyncio.gather(*(worker() for _ in range(concurrency)))


def _index_url(page: int) -> str:
    return f"{BASE}index.php?sort=desc&page={page}"


async def fetch(max_pages: int | None = None, concurrency: int = CONCURRENCY) -> None:
    conn = wmbr_store.connect()
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:
        first = conn.execute("select body from index_pages where page=1").fetchone()
        if first:
            body = first["body"]
        else:
            body = await _get(client, _index_url(1))
            if body:
                with conn:
                    conn.execute(
                        "insert or replace into index_pages values (?,?,?)",
                        (1, int(time.time()), body),
                    )
        total = int(TOTAL_PAGES.search(body).group(1)) if body and TOTAL_PAGES.search(body) else 1
        last = min(total, max_pages) if max_pages else total

        have = {r[0] for r in conn.execute("select page from index_pages")}
        todo = [p for p in range(1, last + 1) if p not in have]
        print(f"index pages to fetch: {len(todo):,} of {last:,} (total {total:,})", flush=True)

        done = [0]

        async def one_page(page: int):
            text = await _get(client, _index_url(page))
            if text:
                with conn:
                    conn.execute(
                        "insert or replace into index_pages values (?,?,?)",
                        (page, int(time.time()), text),
                    )
            done[0] += 1
            if done[0] % 50 == 0:
                print(f"  index {done[0]:,}/{len(todo):,}", flush=True)

        await _pool(todo, one_page, concurrency)

        ids: set[str] = set()
        for (text,) in conn.execute("select body from index_pages where page <= ?", (last,)):
            ids.update(INDEX_PAGE.findall(text))
        ids.discard("0")
        have = {r[0] for r in conn.execute("select id from playlists")}
        todo_ids = sorted(ids - have)
        print(f"playlists to fetch: {len(todo_ids):,} (known {len(ids):,})", flush=True)

        n = [0]

        async def one_playlist(pid: str):
            text = await _get(client, f"{BASE}playlist.php?id={pid}")
            if text:
                with conn:
                    conn.execute(
                        "insert or replace into playlists values (?,?,?)",
                        (pid, int(time.time()), text),
                    )
            n[0] += 1
            if n[0] % 500 == 0:
                print(f"  playlists {n[0]:,}/{len(todo_ids):,}", flush=True)

        await _pool(todo_ids, one_playlist, concurrency)
    conn.close()
    print("done", flush=True)


def _clean(value: str | None) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", value or "")).strip()


def _rows(body: str) -> tuple[str, str, list[dict]]:
    """(show_id, programme, rows) for one playlist page."""
    meta = META.search(body)
    if not meta:
        return "", "", []
    show_id, showstart, _showend = meta.groups()
    programme = _clean(PROGRAMME.search(body).group(1)) if PROGRAMME.search(body) else ""
    out = []
    for chunk in body.split('<div id="wrap')[1:]:
        artist = _clean(ARTIST.search(chunk).group(1)) if ARTIST.search(chunk) else ""
        title = _clean(TITLE.search(chunk).group(1)) if TITLE.search(chunk) else ""
        if not artist or not title:
            continue
        misc = _clean(MISC.search(chunk).group(1)) if MISC.search(chunk) else ""
        if re.search(r"\bBED\b", misc):
            continue
        album = _clean(ALBUM.search(chunk).group(1)) if ALBUM.search(chunk) else ""
        stamp = ROW.search(chunk).group(1) if ROW.search(chunk) else ""
        year = RELEASE_YEAR.search(misc)
        out.append(
            {
                "offset": int(dt.datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S").timestamp())
                if stamp
                else None,
                "artist": artist,
                "title": title,
                "album": album or None,
                "release_year": int(year.group(1)) if year else None,
                "misc": misc or None,
            }
        )
    return show_id, programme, out


def _playlist_rows(pid: str, body: str) -> dict | None:
    show_id, programme, rows = _rows(body)
    meta = META.search(body)
    if not rows or not meta:
        return None
    showstart = meta.group(2)
    try:
        airdate = dt.datetime.strptime(showstart, "%Y/%m/%d %H:%M:%S").date().isoformat()
    except ValueError:
        return None
    return {"pid": pid, "airdate": airdate, "programme": programme or None, "rows": rows}


def build() -> None:
    """Assemble cached playlist pages into wmbr/plays.parquet."""
    conn = wmbr_store.connect()
    if conn.execute("select count(*) from plays").fetchone()[0]:
        keys = (
            "pid",
            "airdate",
            "programme",
            "position",
            "offset",
            "duration",
            "gap_next",
            "artist",
            "title",
            "release_year",
            "station_tags",
            "artist_mbid",
            "isrc",
        )
        rows = [
            dict(zip(keys, r), station="wmbr", album=None)
            for r in conn.execute(
                "select playlist_id, airdate, programme, position, offset, null, gap_next, "
                "artist, title, release_year, null, null, null "
                "from plays order by airdate, playlist_id, position"
            )
        ]
        conn.close()
        _write(rows)
        return

    parts, buf, n = [], [], 0
    for pid, body in conn.execute("select id, body from playlists"):
        parsed = _playlist_rows(pid, body)
        if not parsed:
            continue
        rows = parsed["rows"]
        for i, r in enumerate(rows):
            nxt = rows[i + 1] if i + 1 < len(rows) else None
            if nxt is None:
                gap = None
            elif r["offset"] is not None and nxt["offset"] is not None:
                gap = nxt["offset"] - r["offset"]
            else:
                # no timestamps: order is still a real sequence (NTS case)
                gap = 0
            buf.append(
                {
                    "station": "wmbr",
                    "airdate": parsed["airdate"],
                    "pid": pid,
                    "programme": parsed["programme"],
                    "position": i,
                    "offset": r["offset"],
                    "duration": None,
                    "gap_next": gap,
                    "artist": r["artist"],
                    "title": r["title"],
                    "album": r["album"],
                    "release_year": r["release_year"],
                    "station_tags": [],
                    "artist_mbid": None,
                    "isrc": None,
                }
            )
        if len(buf) >= 100_000:
            part = config.WMBR_DIR / f"part-{n:04d}.parquet"
            pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
            parts.append(part)
            n += 1
            buf = []
    conn.close()

    if buf:
        part = config.WMBR_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)
    if not parts:
        print("no playlists cached yet")
        return
    out = config.WMBR_DIR / "plays.parquet"
    pl.scan_parquet([str(p) for p in parts]).sort(["airdate", "pid", "position"]).sink_parquet(out)
    for p in parts:
        p.unlink()
    df = pl.read_parquet(out)
    print(
        f"wrote {out}: {df.height:,} plays over {df['pid'].n_unique():,} playlists "
        f"and {df['airdate'].n_unique():,} days",
        flush=True,
    )

    from data.transitions.sources.resolve import finalize

    finalize(out)


def _write(rows: list[dict]) -> None:
    out = config.WMBR_DIR / "plays.parquet"
    df = pl.DataFrame(rows, infer_schema_length=None).sort(["airdate", "pid", "position"])
    df.write_parquet(out)
    print(f"wrote {out}: {df.height:,} plays over {df['pid'].n_unique():,} playlists")


def compact() -> None:
    """Move the parsed airplay log out of the cached pages, then reclaim."""
    conn = wmbr_store.connect()
    if conn.execute("select count(*) from plays").fetchone()[0]:
        print("already compacted")
        conn.close()
        return
    buf, n = [], 0
    for pid, body in conn.execute("select id, body from playlists"):
        parsed = _playlist_rows(pid, body)
        if not parsed:
            continue
        rows = parsed["rows"]
        for i, r in enumerate(rows):
            nxt = rows[i + 1] if i + 1 < len(rows) else None
            if nxt is None:
                gap = None
            elif r["offset"] is not None and nxt["offset"] is not None:
                gap = nxt["offset"] - r["offset"]
            else:
                gap = 0
            buf.append(
                (
                    pid,
                    parsed["airdate"],
                    parsed["programme"],
                    i,
                    r["offset"],
                    gap,
                    r["artist"],
                    r["title"],
                    r["album"],
                    r["release_year"],
                    r["misc"],
                )
            )
        if len(buf) >= 50_000:
            with conn:
                conn.executemany("insert or replace into plays values (?,?,?,?,?,?,?,?,?,?,?)", buf)
            buf = []
        n += 1
        if n % 5000 == 0:
            print(f"  playlists {n:,}", flush=True)
    if buf:
        with conn:
            conn.executemany("insert or replace into plays values (?,?,?,?,?,?,?,?,?,?,?)", buf)
    print("clearing bodies", flush=True)
    with conn:
        conn.execute("update playlists set body=''")
        conn.execute("update index_pages set body=''")
    print("vacuuming", flush=True)
    conn.execute("VACUUM")
    conn.close()
    print("done", flush=True)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="WMBR TrackBlaster playlists.")
    ap.add_argument("step", choices=["fetch", "build", "compact"])
    ap.add_argument(
        "--max-pages", type=int, default=None, help="only crawl the newest N index pages"
    )
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.max_pages, args.concurrency))
    elif args.step == "compact":
        compact()
    else:
        build()


if __name__ == "__main__":
    main()
