"""Fetch AcousticBrainz high-level heads (moods, danceability, timbre, voice).

The low-level CSV dumps do not include the classifier heads, so `energy` (Spica's
exact formula) and the mood/timbre axes are missing. This pulls them from the
still-live `/api/v1/high-level` bulk endpoint, 20 MBIDs per request (100 returns
502), and caches the parsed values in SQLite so the run is resumable.
"""

from __future__ import annotations

import asyncio
import time

import httpx
import polars as pl

from . import config, store

AB_API = "https://acousticbrainz.org/api/v1/high-level"
POSITIVE = {
    "mood_aggressive": "aggressive",
    "mood_happy": "happy",
    "mood_sad": "sad",
    "mood_relaxed": "relaxed",
    "mood_party": "party",
    "mood_acoustic": "acoustic",
    "mood_electronic": "electronic",
    "danceability": "danceable",
    "timbre": "bright",
    "voice_instrumental": "instrumental",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS ab_highlevel (
    mbid             TEXT PRIMARY KEY,
    mood_aggressive  REAL,
    mood_happy       REAL,
    mood_sad         REAL,
    mood_relaxed     REAL,
    mood_party       REAL,
    mood_acoustic    REAL,
    mood_electronic  REAL,
    hl_danceability  REAL,
    timbre           REAL,
    instrumental     REAL,
    energy           REAL,
    genre_rosamerica TEXT,
    genre_prob       REAL,
    fetched_at       INTEGER NOT NULL DEFAULT 0
);
"""


def ensure(conn) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def _head(document: dict, name: str) -> float | None:
    node = document.get(name) or {}
    distribution = node.get("all") or {}
    positive = POSITIVE[name]
    if positive in distribution:
        return float(distribution[positive])
    if node.get("value") == positive:
        return float(node.get("probability") or 0.0)
    return None


def parse(document: dict) -> tuple | None:
    high = document.get("highlevel") or {}
    values = {name: _head(high, name) for name in POSITIVE}
    if values["mood_aggressive"] is None and values["danceability"] is None:
        return None
    energy = None
    if all(values[k] is not None for k in (
        "mood_aggressive", "mood_party", "danceability", "mood_acoustic", "mood_relaxed"
    )):
        energy = (
            values["mood_aggressive"]
            + values["mood_party"]
            + values["danceability"]
            + (1.0 - values["mood_acoustic"])
            + (1.0 - values["mood_relaxed"])
        ) / 5.0
        energy = min(1.0, max(0.0, energy))
    genre = high.get("genre_rosamerica") or {}
    return (
        values["mood_aggressive"],
        values["mood_happy"],
        values["mood_sad"],
        values["mood_relaxed"],
        values["mood_party"],
        values["mood_acoustic"],
        values["mood_electronic"],
        values["danceability"],
        values["timbre"],
        values["voice_instrumental"],
        energy,
        genre.get("value"),
        genre.get("probability"),
    )


class RateLimiter:
    """Shared start-time spacing so concurrency cannot exceed the server rate.

    The API advertises 100 requests per ~10 s window. Five starts per second
    leaves headroom and avoids the 429/backoff spiral.
    """

    def __init__(self, interval: float = 0.2) -> None:
        self.interval = interval
        self._next_at = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if self._next_at > now:
                await asyncio.sleep(self._next_at - now)
                now = self._next_at
            self._next_at = now + self.interval


async def _batch(client, mbids, sem, limiter: RateLimiter):
    async with sem:
        for attempt in range(5):
            await limiter.wait()
            try:
                response = await client.get(
                    AB_API, params={"recording_ids": ";".join(mbids)}
                )
                if response.status_code == 429 or response.status_code >= 500:
                    retry = response.headers.get("retry-after")
                    await asyncio.sleep(float(retry) if retry else 2.0)
                    continue
                response.raise_for_status()
                return response.json()
            except Exception:
                await asyncio.sleep(min(30, 2 ** attempt))
        return None


def _rows(data: dict, requested: list[str]) -> list[tuple]:
    mapping = data.get("mbid_mapping") or {}
    reverse = {v: k for k, v in mapping.items()}
    rows = []
    now = int(time.time())
    for mbid in requested:
        key = reverse.get(mbid, mbid)
        document = data.get(key) or data.get(mbid) or {}
        entry = document.get("0") or {}
        parsed = parse(entry) if entry else None
        if parsed is None:
            continue
        rows.append((mbid, *parsed, now))
    return rows


INSERT = """
INSERT OR REPLACE INTO ab_highlevel
    (mbid, mood_aggressive, mood_happy, mood_sad, mood_relaxed, mood_party,
     mood_acoustic, mood_electronic, hl_danceability, timbre, instrumental,
     energy, genre_rosamerica, genre_prob, fetched_at)
VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
"""


async def fetch(concurrency: int = 6, limit: int | None = None) -> None:
    limiter = RateLimiter(interval=0.2)
    conn = store.connect()
    ensure(conn)
    done = {row[0] for row in conn.execute("SELECT mbid FROM ab_highlevel")}
    needed = [
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT recording_id FROM plays "
            "WHERE recording_id IS NOT NULL AND recording_id != ''"
        )
        if row[0] not in done
    ]
    # Only tracks with low-level features can ever enter a pair (pairs require
    # bpm/key), so do not spend requests on the rest.
    features_path = config.AB_DIR / "features.parquet"
    if features_path.exists():
        covered = set(
            pl.read_parquet(features_path, columns=["mbid", "bpm"])
            .filter(pl.col("bpm").is_not_null())["mbid"]
            .to_list()
        )
        needed = [mbid for mbid in needed if mbid in covered]
    if limit:
        needed = needed[:limit]
    batches = [needed[i : i + 20] for i in range(0, len(needed), 20)]
    print(f"mbids to fetch: {len(needed):,} in {len(batches):,} batches", flush=True)

    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    done_batches = written = failed = 0
    async with httpx.AsyncClient(
        headers={"User-Agent": config.KEXP_UA, "Accept": "application/json"},
        timeout=60.0,
        limits=limits,
    ) as client:
        for i in range(0, len(batches), 30):
            chunk = batches[i : i + 30]
            results = await asyncio.gather(
                *(_batch(client, b, sem, limiter) for b in chunk)
            )
            with conn:
                for requested, data in zip(chunk, results):
                    if data is None:
                        failed += 1
                        continue
                    rows = _rows(data, requested)
                    conn.executemany(INSERT, rows)
                    written += len(rows)
            done_batches += len(chunk)
            print(
                f"  {done_batches:,}/{len(batches):,} batches, "
                f"{written:,} rows written, {failed} failed",
                flush=True,
            )
    conn.close()


def build(conn) -> None:
    ensure(conn)
    frame = pl.read_database("SELECT * FROM ab_highlevel", conn).drop("fetched_at")
    target = config.AB_DIR / "highlevel.parquet"
    frame.write_parquet(target)
    covered = frame.filter(pl.col("energy").is_not_null()).height
    print(
        f"wrote {target}: {frame.height:,} rows, {covered:,} with energy "
        f"({100 * covered / max(1, frame.height):.1f}%)"
    )
