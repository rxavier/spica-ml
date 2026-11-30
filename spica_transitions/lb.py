"""Ingest quality-filtered ListenBrainz playlists.

LB playlists are MBID-native and CC0, so they need no ISRC resolution and join
AcousticBrainz directly. The search endpoint is per-query, so we seed it with
genre/mood/decade terms, dedupe, fetch each full playlist, and keep only the
human-curated, cross-artist ones. Algorithmic playlists (Daily Jams, LB Radio)
and bot-added imports are dropped.
"""

from __future__ import annotations

import json
import time

import httpx

from . import corpus

API = "https://api.listenbrainz.org/1"
UA = {"User-Agent": "spica-transitions/0.1 (local research)"}

QUERIES = [
    "jazz","soul","funk","disco","house","techno","ambient","indie","rock","pop",
    "hip-hop","rap","classical","folk","blues","country","metal","punk","electro",
    "synthpop","bossa nova","salsa","cumbia","reggae","dub","trip hop","downtempo",
    "drum and bass","garage","grime","afrobeat","highlife","gospel","r&b","neo soul",
    "dream pop","shoegaze","post punk","new wave","noise","industrial","experimental",
    "idm","breakbeat","big beat","latin","tango","flamenco","fado","chanson","klezmer",
    "celtic","bluegrass","americana","singer songwriter","lo-fi","chillout","lounge",
    "easy listening","soundtrack","video game","anime","k-pop","j-pop","city pop",
    "bollywood","arabic","turkish","greek","balkan","60s","70s","80s","90s","2000s",
    "2010s","2020s","chill","happy","sad","focus","workout","party","late night",
    "rainy day","summer","winter","road trip","morning","evening","drive","cooking",
    "dinner","study","sleep","running",
]


class Client:
    def __init__(self, interval: float = 0.12):
        self.http = httpx.Client(headers=UA, timeout=45.0, follow_redirects=True)
        self.interval = interval
        self.last = 0.0

    def get(self, url: str) -> dict:
        for attempt in range(5):
            wait = self.interval - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            response = self.http.get(url)
            if response.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            response.raise_for_status()
            return response.json()
        response.raise_for_status()
        return {}


def _mbid(playlist: dict) -> str:
    return str(playlist.get("identifier") or "").rstrip("/").split("/")[-1]


def _track_mbid(track: dict) -> str | None:
    ids = track.get("identifier") or []
    if isinstance(ids, str):
        ids = [ids]
    for value in ids:
        if "/recording/" in value:
            return value.rstrip("/").split("/")[-1]
    return None


def _quality(full: dict) -> tuple[bool, str]:
    playlist = full.get("playlist") or {}
    title = playlist.get("title") or ""
    if "daily jams" in title.lower() or "lb radio" in title.lower():
        return False, "algorithmic title"
    ext = (playlist.get("extension") or {}).get(
        "https://musicbrainz.org/doc/jspf#playlist", {}
    )
    if (ext.get("additional_metadata") or {}).get("algorithm_metadata"):
        return False, "algorithm_metadata"
    if ext.get("public") is False:
        return False, "private"
    tracks = playlist.get("track") or []
    if not 10 <= len(tracks) <= 100:
        return False, "track count"
    added = []
    artists = []
    mbids = 0
    for track in tracks:
        text = (track.get("extension") or {}).get(
            "https://musicbrainz.org/doc/jspf#track", {}
        )
        added.append(text.get("added_by") or "")
        artists.append(track.get("creator") or "")
        if _track_mbid(track):
            mbids += 1
    if mbids < 0.9 * len(tracks):
        return False, "missing mbids"
    if sum(1 for a in added if "bot" in a.lower()) > len(tracks) / 2:
        return False, "bot-added"
    same = sum(1 for a, b in zip(artists, artists[1:]) if a and a == b) / max(1, len(tracks) - 1)
    if same > 0.2:
        return False, "same artist"
    if len(set(a for a in artists if a)) < 0.5 * len(tracks):
        return False, "low artist diversity"
    return True, "ok"


def _tracks(full: dict) -> list[dict]:
    out = []
    for track in (full.get("playlist") or {}).get("track") or []:
        duration = track.get("duration")
        if isinstance(duration, int) and duration > 10_000:
            duration = round(duration / 1000)
        out.append(
            {
                "source_track_id": None,
                "isrc": None,
                "mbid": _track_mbid(track),
                "artist": track.get("creator"),
                "title": track.get("title"),
                "album": track.get("album"),
                "duration": duration,
            }
        )
    return out


def run(max_playlists: int = 3000, interval: float = 0.12, max_queries: int | None = None) -> None:
    client = Client(interval)
    conn = corpus.connect()

    candidates: dict[str, dict] = {}
    for query in (QUERIES[:max_queries] if max_queries else QUERIES):
        try:
            data = client.get(
                f"{API}/playlist/search?query={httpx.QueryParams({'q': query})['q']}"
                "&count=100&offset=0"
            )
        except Exception as exc:
            print("search failed", query, exc, flush=True)
            continue
        for item in data.get("playlists") or []:
            playlist = item.get("playlist") or {}
            mbid = _mbid(playlist)
            if mbid and mbid not in candidates:
                candidates[mbid] = playlist
        print(f"search {query!r}: total {data.get('playlist_count')} candidates {len(candidates)}", flush=True)

    print(f"unique candidates: {len(candidates)}", flush=True)
    saved = skipped = 0
    for mbid, meta in candidates.items():
        if saved >= max_playlists:
            print("limit reached", flush=True)
            break
        if corpus.has_playlist(conn, "lb", mbid):
            continue
        try:
            full = client.get(f"{API}/playlist/{mbid}")
        except Exception as exc:
            print("playlist failed", mbid, exc, flush=True)
            continue
        ok, reason = _quality(full)
        if not ok:
            skipped += 1
            continue
        playlist = full.get("playlist") or {}
        ext = (playlist.get("extension") or {}).get(
            "https://musicbrainz.org/doc/jspf#playlist", {}
        )
        corpus.save_playlist(
            conn, "lb", mbid, playlist.get("title"), playlist.get("creator"),
            playlist.get("identifier"), _tracks(full),
            {
                "public": ext.get("public"),
                "annotation": (playlist.get("annotation") or "")[:500],
            },
        )
        saved += 1
        if saved % 25 == 0:
            print(f"  saved {saved}, skipped {skipped}", flush=True)
    print(f"done: saved {saved}, skipped {skipped}", flush=True)
