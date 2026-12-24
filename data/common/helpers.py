"""Shared helpers for the dataset builders."""

from __future__ import annotations

import re

import polars as pl

from data.common import config

PAT = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_MAPS = None
_RG = None


def k(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _recording_genres():
    """Recording-MBID -> genres; only loaded when a caller passes an MBID."""
    global _RG
    if _RG is None:
        _RG = {
            r["mbid"]: (r["genres"] or [])
            for r in pl.read_parquet(config.MB_DIR / "recording_genres_full.parquet").iter_rows(
                named=True
            )
        }
    return _RG


def _maps():
    global _MAPS
    if _MAPS is not None:
        return _MAPS
    ag = pl.read_parquet(config.MB_DIR / "artist_genres_alias_full.parquet")
    canon = pl.read_parquet(config.MB_DIR / "artist_genres_full.parquet")
    by_mbid = {}
    for r in canon.iter_rows(named=True):
        by_mbid.setdefault(r["mbid"], r["genres"] or [])
    for r in ag.iter_rows(named=True):
        by_mbid.setdefault(r["mbid"], r["genres"] or [])
    by_name, by_votes = {}, {}
    for r in canon.iter_rows(named=True):
        key = k(r["artist"])
        votes = float(r.get("votes") or 0)
        if key not in by_name or votes > by_votes.get(key, -1):
            by_name[key] = r["genres"] or []
            by_votes[key] = votes
    for r in ag.iter_rows(named=True):
        key = k(r["artist"])
        votes = float(r.get("votes") or 0)
        if key not in by_name or votes > by_votes.get(key, -1):
            by_name[key] = r["genres"] or []
            by_votes[key] = votes
    _MAPS = (by_mbid, by_name)
    return _MAPS


def clear_caches():
    """Drop the genre maps after a bulk build so the next stage gets the RAM."""
    global _MAPS, _RG
    _MAPS = None
    _RG = None


def genres_for(artist=None, mbid=None, artist_ids=None):
    by_mbid, by_name = _maps()
    gs, how = [], "unknown"
    if mbid:
        rg = _recording_genres()
        if mbid in rg:
            gs = rg[mbid]
            how = "recording_mbid"
    if not gs and artist_ids:
        for a in PAT.findall(artist_ids or ""):
            if a in by_mbid:
                gs += by_mbid[a]
                how = "artist_mbid"
    if not gs:
        gs = by_name.get(k(artist), [])
        how = "artist_name" if gs else how
    return list(dict.fromkeys(gs))[:8], how
