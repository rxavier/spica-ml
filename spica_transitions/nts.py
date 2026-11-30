"""Ingest NTS Radio episode tracklists.

NTS exposes the same undocumented v2 endpoints the website uses. Tracklists are
ordered and carry artist/title, often ISRC, Deezer id, and sometimes a MusicBrainz
recording id. Stored as source='nts' in corpus.sqlite; no audio features.
"""

from __future__ import annotations

import time
from urllib.parse import quote

import httpx

from . import corpus

API = "https://www.nts.live/api/v2"
UA = {"User-Agent": "spica-transitions/0.1 (local research)"}
ID_TITLES = {"id", "unknown", "tbc", "tba", "unreleased", "???"}


class Client:
    def __init__(self, interval: float = 0.15):
        self.http = httpx.Client(headers=UA, timeout=30.0, follow_redirects=True)
        self.interval = interval
        self.last = 0.0

    def get(self, url: str) -> dict:
        for attempt in range(5):
            wait = self.interval - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            r = self.http.get(url)
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"failed: {url}")


def _episode_key(show: str, episode: str) -> str:
    return f"{show}/{episode}"


def _tracks(episode: dict) -> list[dict]:
    block = (episode.get("embeds") or {}).get("tracklist") or {}
    out = []
    for item in block.get("results") or []:
        artist = (item.get("artist") or "").strip()
        title = (item.get("title") or "").strip()
        if not artist or not title or title.lower().strip() in ID_TITLES:
            continue
        out.append({
            "source_track_id": str(item.get("deezer_track_id") or item.get("uid") or ""),
            "isrc": item.get("isrc_id"),
            "mbid": item.get("musicbrainz_track_id"),
            "artist": artist,
            "title": title,
            "album": None,
            "duration": item.get("duration") or item.get("duration_estimate"),
        })
    return out


def _quality(tracks: list[dict]) -> tuple[bool, str]:
    if not 5 <= len(tracks) <= 150:
        return False, "track count"
    artists = [t["artist"].strip().lower() for t in tracks]
    if len(set(artists)) < 3:
        return False, "artist diversity"
    same = sum(1 for a, b in zip(artists, artists[1:]) if a == b) / max(1, len(tracks) - 1)
    if same > 0.5:
        return False, "same artist"
    return True, "ok"


def run(max_episodes: int = 100, offset: int = 0, interval: float = 0.15) -> None:
    client = Client(interval)
    conn = corpus.connect()
    saved = seen = 0
    page = 12
    while saved < max_episodes:
        url = f"{API}/collections/recently-added?limit={page}&offset={offset}"
        try:
            data = client.get(url)
        except Exception as exc:
            print("list failed", exc, flush=True)
            break
        results = data.get("results") or []
        if not results:
            break
        for item in results:
            if saved >= max_episodes:
                break
            seen += 1
            show = item.get("show_alias")
            ep = item.get("episode_alias")
            if not show or not ep:
                continue
            key = _episode_key(show, ep)
            if corpus.has_playlist(conn, "nts", key):
                continue
            try:
                full = client.get(
                    f"{API}/shows/{quote(show)}/episodes/{quote(ep)}"
                )
            except Exception as exc:
                print("  episode failed", key, exc, flush=True)
                continue
            tracks = _tracks(full)
            ok, reason = _quality(tracks)
            if not ok:
                continue
            corpus.save_playlist(
                conn, "nts", key, full.get("name") or ep, show,
                f"https://www.nts.live/shows/{show}/episodes/{ep}", tracks,
                {
                    "show": show,
                    "broadcast": full.get("broadcast"),
                    "genres": [g.get("value") for g in full.get("genres") or []],
                    "moods": [m.get("value") for m in full.get("moods") or []],
                },
            )
            saved += 1
            print(f"  saved {saved}: {full.get('name')!r} ({len(tracks)} tracks)", flush=True)
        offset += len(results)
        if len(results) < page:
            break
    print(f"done: seen {seen}, saved {saved}, offset {offset}", flush=True)
