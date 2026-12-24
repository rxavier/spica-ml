"""WUVT 90.7 FM (Virginia Tech) playlist archive, 2008 onward.

The station publishes a dated archive in two levels:

    /playlists/date/YYYY/M/D   the sets that started that UTC day (with show title)
    /playlists/set/<id>        the ordered track table with exact UTC timestamps

The date page is UTC-day keyed while the heading is US/Eastern; each set page
carries the station-local date and UTC timestamps for every row, so the set
page is authoritative for airdate/gaps.  Sets explicitly labelled
``Automation`` (or with DJ ``Automation``) are scheduler output and skipped.
No durations are published, so `gap_next` is start-to-start.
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

from . import wuvt_store

BASE = "https://www.wuvt.vt.edu"
UA = "Mozilla/5.0 (X11; Linux x86_64) research"
CONCURRENCY = 8


def _dates(start: str, end: str):
    d, stop = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while d < stop:
        yield d
        d += dt.timedelta(days=1)


def _clean(x: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", x))).strip()


def parse_date(body: str) -> list[tuple[str, str]]:
    """(set_id, show_title) pairs listed on a date page."""
    out = []
    for sid, anchor in re.findall(r'<li>\s*<a href="/playlists/set/(\d+)">(.*?)</a>', body, re.S):
        show = _clean(anchor.split("</time>")[-1]).lstrip(":- ").strip()
        out.append((sid, show))
    return out


def parse_set(body: str, sid: str, show: str, date_key: str) -> tuple[str | None, str, list[dict]]:
    """(airdate, dj, rows) for one set page."""
    m = re.search(r"<h3>(.*?)</h3>", body, re.S)
    head = m.group(1) if m else ""
    dj_m = re.search(r'/playlists/dj/\d+">(.*?)</a>', head, re.S)
    dj = _clean(dj_m.group(1)) if dj_m else ""
    t_m = re.search(r"<time[^>]*>([^<]+)</time>", head)
    start_txt = _clean(t_m.group(1)) if t_m else ""
    airdate = start_txt[:10] if re.match(r"\d{4}-\d{2}-\d{2}", start_txt) else date_key
    raw = []
    for tr in re.findall(r'<tr id="t\d+">(.*?)</tr>', body, re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        if len(tds) < 5:
            continue
        tm = re.search(r'datetime="([^"]+)"', tds[0])
        if not tm:
            continue
        try:
            ts = int(dt.datetime.fromisoformat(tm.group(1)).timestamp())
        except ValueError:
            continue
        artist, title = _clean(tds[2]), _clean(tds[3])
        album = _clean(tds[4]) or None
        raw.append({"ts": ts, "artist": artist, "title": title, "album": album})
    rows = []
    prev = None
    for r in raw:
        if not r["artist"] or not r["title"]:
            if prev is not None:
                prev["_break"] = True
            continue
        rows.append(r)
    for i, r in enumerate(rows):
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        r["gap_next"] = (nxt["ts"] - r["ts"]) if nxt is not None and not r.get("_break") else None
    return airdate, dj, rows


async def _pool(items, fn, concurrency: int):
    it = iter(items)

    async def worker():
        for x in it:
            await fn(x)

    await asyncio.gather(*(worker() for _ in range(concurrency)))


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


async def fetch(
    start: str,
    end: str,
    concurrency: int = CONCURRENCY,
    refresh: bool = False,
) -> None:
    conn = wuvt_store.connect()
    have_days = {r[0] for r in conn.execute("select date_key from days")}
    todo_days = [d for d in _dates(start, end) if refresh or d.isoformat() not in have_days]
    print(f"date pages to fetch: {len(todo_days):,} (cached {len(have_days):,})", flush=True)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:
        done = [0]
        failed = [0]

        async def one_day(day: dt.date):
            url = f"{BASE}/playlists/date/{day.year}/{day.month}/{day.day}"
            body = await _get(client, url)
            if body is None:
                failed[0] += 1
                return
            with conn:
                conn.execute(
                    "insert or replace into days values (?,?,?)",
                    (day.isoformat(), int(time.time()), body),
                )
            done[0] += 1
            if done[0] % 250 == 0:
                print(f"  dates {done[0]:,}/{len(todo_days):,} failed {failed[0]:,}", flush=True)

        await _pool(todo_days, one_day, concurrency)

        # Collect set ids from all cached date pages (skips Automation shows).
        have_sets = {r[0] for r in conn.execute("select set_id from sets")}
        pending: dict[str, tuple[str, str]] = {}
        for date_key, body in conn.execute("select date_key, body from days order by date_key"):
            for sid, show in parse_date(body):
                if show.strip().lower() == "automation":
                    continue
                if sid not in have_sets and sid not in pending:
                    pending[sid] = (date_key, show)
        todo_sets = sorted(pending.items(), key=lambda x: int(x[0]))
        print(f"set pages to fetch: {len(todo_sets):,} (sets known {len(have_sets):,})", flush=True)
        done_sets = [0]

        async def one_set(item):
            sid, (date_key, show) = item
            body = await _get(client, f"{BASE}/playlists/set/{sid}")
            if body is None:
                failed[0] += 1
                return
            airdate, dj, rows = parse_set(body, sid, show, date_key)
            if dj.strip().lower() == "automation":
                rows = []
            with conn:
                conn.execute(
                    "insert or replace into sets values (?,?,?,?,?,?,?)",
                    (
                        sid,
                        date_key,
                        airdate,
                        show or dj or None,
                        dj or None,
                        len(rows),
                        int(time.time()),
                    ),
                )
                if rows:
                    conn.execute("delete from plays where set_id=?", (sid,))
                    conn.executemany(
                        "insert or replace into plays values (?,?,?,?,?,?,?,?,?,?)",
                        [
                            (
                                sid,
                                i,
                                airdate,
                                show or dj or None,
                                dj or None,
                                r["ts"],
                                r["gap_next"],
                                r["artist"],
                                r["title"],
                                r["album"],
                            )
                            for i, r in enumerate(rows)
                        ],
                    )
            done_sets[0] += 1
            if done_sets[0] % 500 == 0:
                print(
                    f"  sets {done_sets[0]:,}/{len(todo_sets):,} failed {failed[0]:,}", flush=True
                )

        await _pool(todo_sets, one_set, concurrency)
    conn.close()
    if failed[0]:
        print(f"WARNING: {failed[0]:,} requests failed and were not cached", flush=True)
    print("done", flush=True)


def build(memory_limit: str = "4GB", threads: int = 2, ab_concurrency: int = 8) -> None:
    conn = wuvt_store.connect()
    out = config.WUVT_DIR / "plays.parquet"
    parts, buf, n = [], [], 0

    def flush():
        nonlocal buf, n
        if not buf:
            return
        part = config.WUVT_DIR / f"part-{n:04d}.parquet"
        pl.DataFrame(buf, infer_schema_length=None).write_parquet(part)
        parts.append(part)
        n += 1
        buf = []

    for row in conn.execute(
        "select set_id, position, airdate, programme, offset, gap_next, artist, title, album "
        "from plays order by airdate, set_id, position"
    ):
        sid, pos, airdate, programme, offset, gap, artist, title, album = row
        buf.append(
            {
                "station": "wuvt",
                "airdate": airdate,
                "pid": sid,
                "programme": programme,
                "position": pos,
                "offset": offset,
                "duration": None,
                "gap_next": gap,
                "artist": artist,
                "title": title,
                "album": album,
                "release_year": None,
                "station_tags": [],
                "artist_mbid": None,
                "isrc": None,
            }
        )
        if len(buf) >= 100_000:
            flush()
    conn.close()
    flush()
    if not parts:
        print("no plays cached yet")
        return
    pl.scan_parquet([str(p) for p in parts]).sink_parquet(out)
    for p in parts:
        p.unlink()
    stats = (
        pl.scan_parquet(out)
        .select(
            pl.len().alias("n"),
            pl.col("pid").n_unique().alias("sets"),
            pl.col("airdate").min().alias("first"),
            pl.col("airdate").max().alias("last"),
        )
        .collect()
    )
    print(
        f"wrote {out}: {stats['n'][0]:,} plays over {stats['sets'][0]:,} sets, "
        f"{stats['first'][0]} .. {stats['last'][0]}",
        flush=True,
    )

    from data.transitions.sources.resolve import finalize

    finalize(out, memory_limit, threads, ab_concurrency)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="WUVT playlist archive.")
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--start", default="2008-05-01")
    ap.add_argument("--end", default="2022-01-01", help="exclusive")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--memory-limit", default="4GB")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ab-concurrency", type=int, default=8)
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.start, args.end, args.concurrency, args.refresh))
    else:
        build(args.memory_limit, args.threads, args.ab_concurrency)


if __name__ == "__main__":
    main()
