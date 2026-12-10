"""Fetch KEXP plays into SQLite, resumable by API offset.

KEXP's v2 API is reverse-chronological and ignores airdate filters, so fetching
is addressed by play-row offset. Every page is cached in `raw_pages`, so
re-running only fetches what is missing.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime

import httpx

from . import kexp_store

API = "https://api.kexp.org/v2/plays/"
UA = "spica-transitions/0.1 (local research; contact: rafael@example.com)"
PAGE = 100
CONCURRENCY = 8

INSERT_PLAY = """
INSERT OR REPLACE INTO plays
    (id, airdate, airdate_ts, show_id, song, artist, album, recording_id,
     release_id, release_date, artist_ids, play_type, is_music)
VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
"""


def _epoch(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def parse_page(body: str) -> list[tuple]:
    try:
        payload = json.loads(body)
    except ValueError:
        return []
    rows = []
    for play in payload.get("results") or []:
        song = play.get("song")
        artist = play.get("artist")
        rows.append(
            (
                play.get("id"),
                play.get("airdate"),
                _epoch(play.get("airdate")),
                play.get("show"),
                song,
                artist,
                play.get("album"),
                play.get("recording_id"),
                play.get("release_id"),
                play.get("release_date"),
                json.dumps(play.get("artist_ids") or []),
                play.get("play_type"),
                1 if song and artist else 0,
            )
        )
    return rows


async def _get_page(
    client: httpx.AsyncClient, offset: int, sem: asyncio.Semaphore
) -> tuple[int, str | None]:
    async with sem:
        error = "unknown"
        for attempt in range(4):
            try:
                response = await client.get(API, params={"limit": PAGE, "offset": offset})
                if response.status_code == 429 or response.status_code >= 500:
                    error = f"HTTP {response.status_code}"
                    await asyncio.sleep(min(30, 2**attempt))
                    continue
                response.raise_for_status()
                return offset, response.text
            except Exception as exc:  # network hiccup, retry with backoff
                error = str(exc)
                await asyncio.sleep(min(30, 2**attempt))
        print(f"  offset {offset} failed: {error}", flush=True)
        return offset, None


async def fetch(start: int, end: int, concurrency: int) -> None:
    conn = kexp_store.connect()
    done = {row[0] for row in conn.execute("SELECT offset FROM raw_pages")}
    offsets = [o for o in range(start, end + 1, PAGE) if o not in done]
    print(f"pages to fetch: {len(offsets):,} (already cached: {len(done):,})", flush=True)

    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    headers = {"User-Agent": UA, "Accept": "application/json"}
    written = failed = 0
    async with httpx.AsyncClient(
        headers=headers, timeout=60.0, limits=limits, follow_redirects=True
    ) as client:
        for i in range(0, len(offsets), 50):
            chunk = offsets[i : i + 50]
            tasks = [asyncio.create_task(_get_page(client, o, sem)) for o in chunk]
            for finished in asyncio.as_completed(tasks):
                offset, body = await finished
                if body is None:
                    failed += 1
                    continue
                with conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO raw_pages(offset, fetched_at, body) VALUES (?,?,?)",
                        (offset, int(time.time()), body),
                    )
                    conn.executemany(INSERT_PLAY, parse_page(body))
                written += 1
            print(
                f"  {min(i + 50, len(offsets)):,}/{len(offsets):,} pages "
                f"(written {written:,}, failed {failed:,})",
                flush=True,
            )
    conn.close()


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Fetch KEXP plays into SQLite.")
    ap.add_argument("--start", type=int, default=0, help="first play-row offset")
    ap.add_argument("--end", type=int, required=True, help="last play-row offset (inclusive)")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    args = ap.parse_args()
    asyncio.run(fetch(args.start, args.end, args.concurrency))


if __name__ == "__main__":
    main()
