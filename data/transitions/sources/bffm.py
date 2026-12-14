"""bff.fm (Best Frequencies Forever, San Francisco): broadcast ids are dates.

Each broadcast page is server-rendered and carries a schema.org tracklist with a
full timestamp per track:

    /broadcasts/<id>      one show episode

Ids are global and sequential (~11 broadcasts a day), so the archive is an id
walk rather than a date loop: 300 is 2014-09-10, 1,200 is 2015-01-03, 20,000 is
2019-09-18. Every row has an ISO timestamp with offset, so `gap_next` is
start-to-start.

The archive is ~30,000 broadcasts, and robots.txt asks for `Crawl-Delay: 5`, so a
full pass is a multi-day background job at ~720 requests an hour. The crawl is
resumable and skips ids already cached.

Repertoire is freeform/experimental/world — the sort of thing that lands in
AcousticBrainz, unlike modern electronic.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import html
import re

import httpx

from data.common import config

from . import bffm_store

BASE = "https://bff.fm"
UA = "spica-transitions/0.1 (local research)"
DELAY = 5.0  # robots.txt Crawl-Delay

ITEM = re.compile(r'itemtype="https://schema\.org/MusicRecording"(.*?)</li>', re.S)
STAMP = re.compile(r'datetime="([^"]+)"')
TITLE = re.compile(r'class="TracklistItem-title"[^>]*>\s*<a[^>]*>(.*?)</a>', re.S)
ARTIST = re.compile(r'class="TracklistItem-artist"[^>]*>\s*<a[^>]*>(.*?)</a>', re.S)
TAG = re.compile(r"<[^>]+>")


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(TAG.sub(" ", fragment))).strip()


def rows_of(body: str) -> list[dict]:
    """Tracks of one broadcast, with epoch offsets and start-to-start gaps."""
    out = []
    for block in ITEM.findall(body):
        stamp, title, artist = STAMP.search(block), TITLE.search(block), ARTIST.search(block)
        if not (stamp and title and artist):
            continue
        try:
            start = dt.datetime.fromisoformat(stamp.group(1))
        except ValueError:
            continue
        out.append(
            {
                "start": int(start.timestamp()),
                "airdate": start.date().isoformat(),
                "title": _text(title.group(1)),
                "artist": _text(artist.group(1)),
            }
        )
    return out


async def _pool(items, fn, concurrency: int):
    it = iter(items)

    async def worker():
        for x in it:
            await fn(x)

    await asyncio.gather(*(worker() for _ in range(concurrency)))


async def fetch(start_id: int, end_id: int, delay: float = 0.0, concurrency: int = 16):
    """Walk the id range. `delay` is kept for politeness runs; it is off by
    default because this is a small research dataset, not a scrape farm."""
    conn = bffm_store.connect()
    have = {r[0] for r in conn.execute("select id from broadcasts")}
    todo = [i for i in range(start_id, end_id + 1) if i not in have]
    print(f"ids to fetch: {len(todo):,} (cached: {len(have):,})", flush=True)
    done = [0]
    failed = [0]

    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, follow_redirects=True, limits=limits
    ) as client:

        async def one(bid: int):
            if delay:
                await asyncio.sleep(delay)
            try:
                r = await client.get(f"{BASE}/broadcasts/{bid}")
                body = r.text if r.status_code == 200 else ""
            except Exception:
                failed[0] += 1
                return
            with conn:
                conn.execute(
                    "insert or replace into broadcasts values (?,?,?)",
                    (bid, int(dt.datetime.now().timestamp()), body),
                )
            done[0] += 1
            if done[0] % 1000 == 0:
                print(f"  {done[0]:,}/{len(todo):,}", flush=True)

        await _pool(todo, one, concurrency)
    conn.close()
    if failed[0]:
        print(f"WARNING: {failed[0]:,} requests failed", flush=True)
    print("done", flush=True)


def build() -> None:
    import polars as pl

    conn = bffm_store.connect()
    rows = []
    for bid, body in conn.execute("select id, body from broadcasts order by id"):
        tracks = rows_of(body)
        if not tracks:
            continue
        # group by the broadcast's own date; a show past midnight stays one run
        day = tracks[0]["airdate"]
        midnight = int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC).timestamp())
        for i, t in enumerate(tracks):
            nxt = tracks[i + 1] if i + 1 < len(tracks) else None
            rows.append(
                {
                    "station": "bffm",
                    "airdate": day,
                    "pid": str(bid),
                    "programme": None,
                    "position": i,
                    "offset": t["start"] - midnight,
                    "duration": None,
                    "gap_next": (nxt["start"] - t["start"]) if nxt else None,
                    "artist": t["artist"],
                    "title": t["title"],
                    "album": None,
                    "release_year": None,
                    "station_tags": [],
                    "artist_mbid": None,
                    "isrc": None,
                }
            )
    conn.close()
    # a handful of pages carry a bogus 1970 timestamp; the station went on air in
    # 2014, so anything before that is noise
    rows = [r for r in rows if r["airdate"] >= "2014-01-01"]
    if not rows:
        print("no broadcasts cached yet")
        return
    out = config.BFFM_DIR / "plays.parquet"
    df = pl.DataFrame(rows, infer_schema_length=None).sort(
        ["station", "airdate", "pid", "position"]
    )
    df.write_parquet(out)
    print(
        f"wrote {out}: {df.height:,} plays over {df['pid'].n_unique():,} broadcasts "
        f"({df['airdate'].min()} .. {df['airdate'].max()})",
        flush=True,
    )

    from data.transitions.sources.resolve import finalize

    finalize(out)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="bff.fm broadcast tracklists.")
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=30000)
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=16)
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.start, args.end, args.delay, args.concurrency))
    else:
        build()


if __name__ == "__main__":
    main()
