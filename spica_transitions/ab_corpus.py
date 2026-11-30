"""AcousticBrainz features for the playlist corpus.

Fetches the full high-level document (all heads, not just the ten) for every
MBID in corpus.sqlite, and filters the already-downloaded low-level CSVs to the
same MBID set. Outputs data/ab/corpus_features.parquet for the next model.
"""

from __future__ import annotations

import asyncio
import time

import httpx
import polars as pl

from . import ab, config, corpus, highlevel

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
CATEGORICAL = (
    "genre_rosamerica", "genre_dortmund", "genre_electronic",
    "genre_tzanetakis", "moods_mirex", "tonal_atonal", "gender",
    "ismir04_rhythm",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS ab_highlevel_full (
    mbid TEXT PRIMARY KEY,
    mood_aggressive REAL, mood_happy REAL, mood_sad REAL, mood_relaxed REAL,
    mood_party REAL, mood_acoustic REAL, mood_electronic REAL,
    danceability REAL, timbre REAL, voice_instrumental REAL, energy REAL,
    genre_rosamerica TEXT, genre_rosamerica_prob REAL,
    genre_dortmund TEXT, genre_dortmund_prob REAL,
    genre_electronic TEXT, genre_electronic_prob REAL,
    genre_tzanetakis TEXT, genre_tzanetakis_prob REAL,
    moods_mirex TEXT, moods_mirex_prob REAL,
    tonal_atonal TEXT, tonal_atonal_prob REAL,
    gender TEXT, gender_prob REAL,
    ismir04_rhythm TEXT, ismir04_rhythm_prob REAL,
    fetched_at INTEGER NOT NULL DEFAULT 0
);
"""


def ensure(conn) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


def _head(high: dict, name: str) -> float | None:
    node = high.get(name) or {}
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
        energy = min(1.0, max(0.0, (
            values["mood_aggressive"] + values["mood_party"] + values["danceability"]
            + (1 - values["mood_acoustic"]) + (1 - values["mood_relaxed"])
        ) / 5.0))
    row = [
        values["mood_aggressive"], values["mood_happy"], values["mood_sad"],
        values["mood_relaxed"], values["mood_party"], values["mood_acoustic"],
        values["mood_electronic"], values["danceability"], values["timbre"],
        values["voice_instrumental"], energy,
    ]
    for name in CATEGORICAL:
        node = high.get(name) or {}
        row += [node.get("value"), node.get("probability")]
    return tuple(row)


INSERT = (
    "INSERT OR REPLACE INTO ab_highlevel_full VALUES ("
    + ",".join("?" for _ in range(29))
    + ")"
)


async def _batch(client, mbids, sem, limiter):
    async with sem:
        for attempt in range(5):
            await limiter.wait()
            try:
                response = await client.get(
                    AB_API, params={"recording_ids": ";".join(mbids)}
                )
                if response.status_code in (429, 500, 502, 503):
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
                response.raise_for_status()
                return response.json()
            except Exception:
                await asyncio.sleep(2 * (attempt + 1))
        return None


def _rows(data: dict, requested: list[str]) -> list[tuple]:
    mapping = data.get("mbid_mapping") or {}
    reverse = {v: k for k, v in mapping.items()}
    out = []
    for mbid in requested:
        key = reverse.get(mbid, mbid)
        entry = (data.get(key) or data.get(mbid) or {}).get("0") or {}
        parsed = parse(entry) if entry else None
        if parsed is not None:
            out.append((mbid, *parsed, int(time.time())))
    return out


async def fetch_all(limit: int | None = None, concurrency: int = 20) -> None:
    conn = corpus.connect()
    ensure(conn)
    done = {row[0] for row in conn.execute("SELECT mbid FROM ab_highlevel_full")}
    needed = [
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT mbid FROM playlist_tracks"
            " WHERE mbid IS NOT NULL AND mbid != ''"
        )
        if row[0] not in done
    ]
    if limit:
        needed = needed[:limit]
    batches = [needed[i:i + 20] for i in range(0, len(needed), 20)]
    print(f"ab mbids: {len(needed):,} in {len(batches):,} batches", flush=True)
    sem = asyncio.Semaphore(concurrency)
    limiter = highlevel.RateLimiter(0.2)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    written = 0
    async with httpx.AsyncClient(
        headers={"User-Agent": config.KEXP_UA}, timeout=60.0, limits=limits
    ) as client:
        for i in range(0, len(batches), 30):
            chunk = batches[i:i + 30]
            results = await asyncio.gather(*(_batch(client, b, sem, limiter) for b in chunk))
            with conn:
                for requested, data in zip(chunk, results):
                    if data is None:
                        continue
                    rows = _rows(data, requested)
                    conn.executemany(INSERT, rows)
                    written += len(rows)
            print(f"  {min(i + 30, len(batches)):,}/{len(batches):,} batches, {written:,} rows", flush=True)
    print(f"done: {written:,} high-level rows", flush=True)


def build_lowlevel() -> None:
    conn = corpus.connect()
    mbids = [r[0] for r in conn.execute(
        "SELECT DISTINCT mbid FROM playlist_tracks WHERE mbid IS NOT NULL AND mbid != ''"
    )]
    needed = pl.DataFrame({"mbid": mbids}).lazy()
    print(f"low-level mbids: {len(mbids):,}", flush=True)
    sets = {}
    for name in ("rhythm", "tonal", "lowlevel"):
        csv_path = config.AB_DIR / f"{name}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        print(f"scanning {name} ...", flush=True)
        sets[name] = ab._scan(csv_path, needed)
    rhythm = sets["rhythm"].select(["mbid", *ab.RHYTHM_COLS]).rename(ab.RHYTHM_COLS)
    tonal = sets["tonal"].select(["mbid", *ab.TONAL_COLS]).rename(ab.TONAL_COLS)
    low = sets["lowlevel"].select(["mbid", *ab.LOWLEVEL_COLS]).rename(ab.LOWLEVEL_COLS)
    out = (
        pl.DataFrame({"mbid": mbids}).unique()
        .join(rhythm, on="mbid", how="left")
        .join(tonal, on="mbid", how="left")
        .join(low, on="mbid", how="left")
    )
    target = config.AB_DIR / "corpus_lowlevel.parquet"
    out.write_parquet(target)
    print(f"wrote {target}: {out.height:,} rows", flush=True)


def build_full() -> None:
    conn = corpus.connect()
    ensure(conn)
    high = pl.read_database("SELECT * FROM ab_highlevel_full", conn).drop("fetched_at")
    low_path = config.AB_DIR / "corpus_lowlevel.parquet"
    low = pl.read_parquet(low_path) if low_path.exists() else pl.DataFrame({"mbid": []})
    out = low.join(high, on="mbid", how="left") if high.height else low
    target = config.AB_DIR / "corpus_features.parquet"
    out.write_parquet(target)
    print(f"wrote {target}: {out.height:,} rows", flush=True)
