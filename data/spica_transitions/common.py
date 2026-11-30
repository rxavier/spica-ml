"""Shared helpers for the dataset builders."""

from __future__ import annotations

import re
import zlib

import polars as pl

from . import config

PAT = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_MAPS = None


def k(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def split_hash(v):
    h = zlib.crc32(str(v).encode()) % 10
    return "train" if h < 8 else ("val" if h == 8 else "test")


def _maps():
    global _MAPS
    if _MAPS is not None:
        return _MAPS
    rg = {
        r["mbid"]: (r["genres"] or [])
        for r in pl.read_parquet(config.MB_DIR / "recording_genres_full.parquet").iter_rows(
            named=True
        )
    }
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
    _MAPS = (rg, by_mbid, by_name)
    return _MAPS


def genres_for(artist=None, mbid=None, artist_ids=None):
    rg, by_mbid, by_name = _maps()
    gs, how = [], "unknown"
    if mbid and mbid in rg:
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
