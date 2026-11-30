"""Ingest Deezer editorial playlists.

Editors are discovered from the chart and editorial pages, then every playlist
they own is fetched in order. Editorial playlists are the quality tier: 50-300
tracks, cross-artist, ISRC on every track. Stored in corpus.sqlite; ISRC -> MBID
resolution is a separate step because the MusicBrainz lookup is slow.

The Deezer developer terms restrict extraction/AI training. This is a local,
non-commercial research corpus; the operator accepts that. Nothing here is
redistributed.
"""

from __future__ import annotations

import time

import httpx

from . import corpus

API = "https://api.deezer.com"
UA = {"User-Agent": "spica-transitions/0.1 (local research)"}


class Client:
    def __init__(self, interval: float = 0.2):
        self.http = httpx.Client(headers=UA, timeout=30.0, follow_redirects=True)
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


def _pages(client: Client, url: str):
    while url:
        data = client.get(url)
        for item in data.get("data") or []:
            yield item
        url = data.get("next")


def editors(client: Client) -> dict[int, str]:
    found: dict[int, str] = {}
    genre_ids = [0]
    try:
        genre_ids += [int(g["id"]) for g in client.get(f"{API}/genre").get("data") or []
                      if g.get("id") is not None]
    except Exception as exc:
        print("genre list failed", exc)
    seeds = [f"{API}/chart/{gid}/playlists?limit=100" for gid in dict.fromkeys(genre_ids)]
    for seed in seeds:
        try:
            for playlist in _pages(client, seed):
                user = playlist.get("user") or {}
                if "editor" in (user.get("name") or "").lower() and user.get("id"):
                    found[user["id"]] = user["name"]
        except Exception as exc:
            print("seed failed", seed, exc)
    return found


def _tracks(client: Client, playlist_id: int, cap: int = 300) -> list[dict]:
    out = []
    for item in _pages(client, f"{API}/playlist/{playlist_id}/tracks?limit=100"):
        out.append(item)
        if len(out) >= cap:
            break
    return [
        {
            "source_track_id": str(t.get("id") or ""),
            "isrc": t.get("isrc"),
            "mbid": None,
            "artist": (t.get("artist") or {}).get("name"),
            "title": t.get("title"),
            "album": (t.get("album") or {}).get("title"),
            "duration": t.get("duration"),
        }
        for t in out
    ]


def _search_terms(client: Client) -> list[str]:
    terms: list[str] = []
    try:
        genres = client.get(f"{API}/genre").get("data") or []
        terms += [g.get("name") for g in genres if g.get("name")]
    except Exception as exc:
        print("genre list failed", exc)
    try:
        artists = client.get(f"{API}/chart/0/artists?limit=100").get("data") or []
        terms += [a.get("name") for a in artists if a.get("name")]
    except Exception as exc:
        print("artist chart failed", exc)
    return list(dict.fromkeys(terms))


def search(max_playlists: int | None = None, interval: float = 0.2,
           max_terms: int | None = None) -> None:
    client = Client(interval)
    conn = corpus.connect()
    terms = _search_terms(client)
    if max_terms:
        terms = terms[:max_terms]
    print(f"search terms: {len(terms)}", flush=True)
    saved = seen = rejected = 0
    for term in terms:
        print(f"term {term!r}", flush=True)
        try:
            pages = _pages(client, f"{API}/search/playlist?q={term}&limit=100")
            for playlist in pages:
                seen += 1
                if max_playlists and saved >= max_playlists:
                    print(f"limit reached: seen {seen}, saved {saved}, rejected {rejected}", flush=True)
                    return
                pid = str(playlist.get("id") or "")
                if not pid or corpus.has_playlist(conn, "deezer", pid):
                    continue
                try:
                    tracks = _tracks(client, int(pid))
                except Exception as exc:
                    rejected += 1
                    continue
                if not 20 <= len(tracks) <= 300:
                    rejected += 1
                    continue
                if sum(1 for t in tracks if t["isrc"]) < 0.9 * len(tracks):
                    rejected += 1
                    continue
                artists = [t["artist"] for t in tracks]
                same = sum(1 for a, b in zip(artists, artists[1:]) if a and a == b) / max(1, len(tracks) - 1)
                if same > 0.05:
                    rejected += 1
                    continue
                corpus.save_playlist(
                    conn, "deezer", pid, playlist.get("title"),
                    (playlist.get("user") or {}).get("name"),
                    playlist.get("link"), tracks,
                    {"query": term},
                )
                saved += 1
                print(f"  saved {saved}: {playlist.get('title')!r} ({len(tracks)} tracks)", flush=True)
        except Exception as exc:
            print("  search failed", term, exc, flush=True)
    print(f"done: seen {seen}, saved {saved}, rejected {rejected}", flush=True)


def run(max_playlists: int | None = None, interval: float = 0.2) -> None:
    client = Client(interval)
    conn = corpus.connect()
    found = editors(client)
    print(f"editors: {len(found)}", flush=True)
    saved = seen = 0
    for user_id, name in found.items():
        print(f"editor {name} ({user_id})", flush=True)
        for playlist in _pages(client, f"{API}/user/{user_id}/playlists?limit=100"):
            seen += 1
            if max_playlists and saved >= max_playlists:
                print("limit reached", flush=True)
                return
            pid = str(playlist.get("id") or "")
            if not pid or corpus.has_playlist(conn, "deezer", pid):
                continue
            try:
                tracks = _tracks(client, int(pid))
            except Exception as exc:
                print("  playlist failed", pid, exc, flush=True)
                continue
            if not 20 <= len(tracks) <= 300:
                continue
            if sum(1 for t in tracks if t["isrc"]) < 0.9 * len(tracks):
                continue
            artists = [t["artist"] for t in tracks]
            same = sum(1 for a, b in zip(artists, artists[1:]) if a and a == b) / max(1, len(tracks) - 1)
            if same > 0.05:
                continue
            corpus.save_playlist(
                conn, "deezer", pid, playlist.get("title"), name,
                playlist.get("link"), tracks,
                {"editor": name, "editor_id": user_id},
            )
            saved += 1
            print(f"  saved {saved}: {playlist.get('title')!r} ({len(tracks)} tracks)", flush=True)
    print(f"done: seen {seen}, saved {saved}", flush=True)
