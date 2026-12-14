"""NTS: DJ radio shows with timestamped tracklists.

NTS publishes an unofficial v2 JSON API. A show has episodes, an episode has a
tracklist whose entries carry the seconds offset into the mix, so consecutive
tracks are real transitions with real gaps — unlike a mix CD, where only the order
is known.

    fetch   /api/v2/shows -> episodes per show -> tracklist per episode
    build   one sequence per episode, ordered by the tracklist

The API caps pages at 12, so both listings are paginated by offset.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import re
import time

import httpx
import polars as pl

from data.common import config

from . import nts_store

API = "https://www.nts.live/api/v2"
UA = "spica-transitions/0.1 (local research)"
PAGE = 12
CONCURRENCY = 10
SITEMAPS = ("https://www.nts.live/sitemap1.xml.gz", "https://www.nts.live/sitemap2.xml.gz")


async def _get(client: httpx.AsyncClient, sem: asyncio.Semaphore, url: str) -> dict:
    for attempt in range(4):
        async with sem:
            try:
                r = await client.get(url)
                if r.status_code == 429 or r.status_code >= 500:
                    await asyncio.sleep(min(30, 2**attempt))
                    continue
                if r.status_code == 404:
                    return {}
                r.raise_for_status()
                return r.json()
            except Exception:
                await asyncio.sleep(min(30, 2**attempt))
    return {}


async def _paged(client, sem, path: str) -> list[dict]:
    """First page gives the count; the rest are fetched concurrently."""
    first = await _get(client, sem, f"{API}{path}?limit={PAGE}&offset=0")
    out = first.get("results") or []
    total = (first.get("metadata") or {}).get("resultset", {}).get("count") or 0
    offsets = list(range(PAGE, total, PAGE))
    if offsets:
        docs = await asyncio.gather(
            *(_get(client, sem, f"{API}{path}?limit={PAGE}&offset={o}") for o in offsets)
        )
        for doc in docs:
            out += doc.get("results") or []
    return out


async def fetch(concurrency: int = CONCURRENCY, limit_shows: int = 0) -> None:
    conn = nts_store.connect()
    now = int(time.time())
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(
        headers={"User-Agent": UA}, timeout=60, limits=limits, follow_redirects=True
    ) as client:
        # The shows listing stops at offset 1,008, so discovery comes from the
        # sitemaps, which carry every show (and episode) URL.
        aliases = set()
        for url in SITEMAPS:
            r = await client.get(url)
            raw = r.content
            try:  # httpx may already have decoded the gzip transport encoding
                text = gzip.decompress(raw).decode()
            except OSError:
                text = raw.decode()
            aliases |= set(re.findall(r"/shows/([a-z0-9-]+)", text))
        with conn:
            conn.executemany(
                "INSERT OR IGNORE INTO shows(show_alias, name, fetched_at) VALUES (?,?,?)",
                [(a, None, now) for a in sorted(aliases)],
            )
        print(f"shows from sitemap: {len(aliases):,}", flush=True)

        todo = [
            r[0]
            for r in conn.execute(
                "SELECT show_alias FROM shows WHERE episodes_fetched = 0 ORDER BY show_alias"
            )
        ]
        if limit_shows:
            todo = todo[:limit_shows]

        started = time.time()

        async def one_show(alias: str) -> None:
            episodes = await _paged(client, sem, f"/shows/{alias}/episodes")
            with conn:
                conn.executemany(
                    "INSERT OR IGNORE INTO episodes(episode_alias, show_alias, broadcast, "
                    "name, fetched_at) VALUES (?,?,?,?,?)",
                    [
                        (e["episode_alias"], alias, e.get("broadcast"), e.get("name"), now)
                        for e in episodes
                        if e.get("episode_alias")
                    ],
                )
                conn.execute("UPDATE shows SET episodes_fetched = 1 WHERE show_alias = ?", (alias,))

        tasks = [asyncio.create_task(one_show(a)) for a in todo]
        for i, fut in enumerate(asyncio.as_completed(tasks), 1):
            await fut
            if i % 100 == 0:
                n = conn.execute("SELECT count(*) FROM episodes").fetchone()[0]
                print(
                    f"  shows {i}/{len(todo)}  episodes {n:,}  "
                    f"{(time.time() - started) / i:.2f}s/show",
                    flush=True,
                )

        pending = [
            r
            for r in conn.execute(
                "SELECT e.episode_alias, e.show_alias FROM episodes e "
                "WHERE e.tracklist_fetched = 0 ORDER BY e.show_alias, e.episode_alias"
            )
        ]
        print(f"tracklists to fetch: {len(pending):,}", flush=True)
        started = time.time()

        async def one(episode_alias: str, show_alias: str) -> None:
            doc = await _get(
                client, sem, f"{API}/shows/{show_alias}/episodes/{episode_alias}/tracklist"
            )
            rows = []
            for pos, t in enumerate(doc.get("results") or []):
                artist = (t.get("artist") or "").strip()
                title = (t.get("title") or "").strip()
                if not artist or not title:
                    continue
                duration = t.get("duration") or t.get("duration_estimate")
                rows.append(
                    (
                        episode_alias,
                        pos,
                        artist,
                        title,
                        int(t["offset"]) if t.get("offset") is not None else None,
                        int(duration) if duration is not None else None,
                        t.get("isrc_id"),
                        t.get("musicbrainz_track_id"),
                    )
                )
            with conn:
                conn.execute("DELETE FROM tracklists WHERE episode_alias = ?", (episode_alias,))
                conn.executemany("INSERT OR REPLACE INTO tracklists VALUES (?,?,?,?,?,?,?,?)", rows)
                conn.execute(
                    "UPDATE episodes SET tracklist_fetched = 1 WHERE episode_alias = ?",
                    (episode_alias,),
                )

        tasks = [asyncio.create_task(one(a, s)) for a, s in pending]
        for i, fut in enumerate(asyncio.as_completed(tasks), 1):
            await fut
            if i % 500 == 0:
                print(
                    f"  tracklists {i:,}/{len(pending):,}  "
                    f"{(time.time() - started) / i * 1000:.0f}ms each",
                    flush=True,
                )
    conn.close()


def build() -> None:
    conn = nts_store.connect()
    rows = conn.execute(
        "SELECT e.episode_alias, e.broadcast, t.position, t.artist, t.title, "
        "t.offset, t.duration, t.isrc FROM episodes e "
        "JOIN tracklists t ON t.episode_alias = e.episode_alias "
        "ORDER BY e.broadcast, e.episode_alias, t.position"
    ).fetchall()
    conn.close()

    plays: list[dict] = []
    episode: list[tuple] = []
    previous = None

    def flush_run() -> None:
        for i, (airdate, pid, artist, title, offset, duration, isrc) in enumerate(episode):
            nxt = episode[i + 1] if i + 1 < len(episode) else None
            gap = None
            if nxt:
                if offset is not None and duration is not None and nxt[4] is not None:
                    gap = nxt[4] - (offset + duration)
                else:
                    # Older tracklists carry no offsets; the order is still a real
                    # sequence, so keep the episode together rather than splitting it
                    # at every track.
                    gap = 0
            plays.append(
                {
                    "station": "nts",
                    "airdate": airdate,
                    "pid": pid,
                    "programme": None,
                    "position": i,
                    "offset": offset,
                    "duration": duration,
                    "gap_next": gap,
                    "artist": artist,
                    "title": title,
                    "release_year": None,
                    "station_tags": [],
                    "artist_mbid": None,
                    "isrc": isrc,
                }
            )

    for episode_alias, broadcast, _pos, artist, title, offset, duration, isrc in rows:
        airdate = (broadcast or "")[:10]
        if not airdate:
            continue
        if previous is not None and episode_alias != previous:
            flush_run()
            episode = []
        episode.append((airdate, episode_alias, artist, title, offset, duration, isrc))
        previous = episode_alias
    flush_run()

    out = config.DATA / "nts" / "plays.parquet"
    df = pl.DataFrame(plays, infer_schema_length=None)
    df.write_parquet(out)
    print(
        f"wrote {out}: {df.height:,} plays over "
        f"{df['pid'].n_unique():,} episodes, {df['airdate'].n_unique():,} days"
    )

    from data.transitions.sources.resolve import finalize

    finalize(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fetch", "build"])
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--limit-shows", type=int, default=0)
    args = ap.parse_args()
    if args.step == "fetch":
        asyncio.run(fetch(args.concurrency, args.limit_shows))
    else:
        build()


if __name__ == "__main__":
    main()
