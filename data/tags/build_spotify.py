"""Build the Spotify-target table: MBID, 377 low-level features, Spotify attributes.

Matches recordings to label rows in ``GD-Studio/embeat_45m_spotify_tracks``
with ISRC first, then optionally the exact artist/title matches produced by
``data.tags.resolve_artist_title``:

    python -m data.tags.build_spotify --embeat ~/embeat/data \
        --isrc-map data/data/mb/isrc_map.parquet \
        --artist-title tables/artist_title_matches.parquet \
        --meta prep/meta.json --tracks data/data/output/tracks.parquet \
        --out spotify_tags.npz

``--matched mbid,isrc.parquet`` is still accepted in place of ``--isrc-map`` for
a precomputed ISRC match table.  Duplicate MBIDs keep ISRC matches over
artist/title matches; the chosen source is stored as ``match_method``.

Targets are Spotify's own model outputs (valence, energy, danceability,
instrumentalness, acousticness, speechiness, liveness) plus tempo and loudness.
Continuous, so the student regresses them rather than classifying vibes.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

from data.common import config

TARGETS = [
    "valence",
    "energy",
    "danceability",
    "instrumentalness",
    "acousticness",
    "speechiness",
    "liveness",
    "tempo",
    "loudness",
]

ISRC_NORM = "upper(regexp_replace({col}, '[^A-Za-z0-9]', '', 'g'))"


def _embeat_glob(value: str) -> str:
    path = Path(value).expanduser()
    if path.is_file():
        return str(path)
    for directory in (path, path / "data"):
        if directory.is_dir() and any(directory.glob("*.parquet")):
            return str(directory / "*.parquet")
    if "*" in value:
        return str(path)
    raise FileNotFoundError(f"no embeat parquet shards under {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeat", required=True, help="embeat directory or parquet glob")
    ap.add_argument(
        "--matched",
        default=None,
        help="precomputed mbid,isrc parquet; overrides --isrc-map",
    )
    ap.add_argument(
        "--isrc-map",
        default=str(config.MB_DIR / "isrc_map.parquet"),
        help="MusicBrainz isrc_map.parquet; used when --matched is not given",
    )
    ap.add_argument(
        "--artist-title",
        default=None,
        help="optional mbid,isrc,match_method parquet from data.tags.resolve_artist_title",
    )
    ap.add_argument(
        "--ab",
        default=str(Path.home() / "spica-cache" / "ab"),
        help="AB lowlevel parquet directory",
    )
    ap.add_argument(
        "--ab-extra", default=None, help="second lowlevel parquet (newly fetched MBIDs)"
    )
    ap.add_argument("--meta", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--memory-limit", default="11GB")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--temp-dir", default=str(config.TMP / "build_spotify"))
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text())
    cols = [c[3:] for c in meta["lowlevel"]["columns"]]
    mean = np.asarray(meta["lowlevel_mean"], dtype=np.float32)
    std = np.asarray(meta["lowlevel_std"], dtype=np.float32)
    print(f"feature scaling: {meta.get('lowlevel_scaling', 'default')}", flush=True)

    embeat = _embeat_glob(args.embeat)
    temp_dir = Path(args.temp_dir).expanduser()
    temp_dir.mkdir(parents=True, exist_ok=True)
    rows_path = temp_dir / "spica-spotify-rows.parquet"

    con = duckdb.connect()
    con.execute(f"SET threads={args.threads}")
    con.execute(f"SET memory_limit='{args.memory_limit}'")
    con.execute(f"SET temp_directory='{temp_dir}'")
    con.execute(
        f"""CREATE TABLE rows AS
        SELECT isrc, {", ".join(TARGETS)}, popularity,
               row_number() OVER (PARTITION BY isrc ORDER BY popularity DESC) AS rn
        FROM read_parquet('{embeat}')
        WHERE isrc IS NOT NULL AND length(isrc) >= 12"""
    )

    con.execute(
        "CREATE TABLE pairs (mbid VARCHAR, isrc VARCHAR, priority INTEGER, match_method VARCHAR)"
    )
    if args.matched:
        con.execute(
            f"""INSERT INTO pairs
            SELECT DISTINCT CAST(mbid AS VARCHAR), {ISRC_NORM.format(col="isrc")}, 0, 'isrc'
            FROM read_parquet('{args.matched}')
            WHERE isrc IS NOT NULL"""
        )
    else:
        con.execute(
            f"""INSERT INTO pairs
            SELECT DISTINCT CAST(i.mbid AS VARCHAR), {ISRC_NORM.format(col="i.isrc")}, 0, 'isrc'
            FROM read_parquet('{args.isrc_map}') i
            JOIN rows r ON {ISRC_NORM.format(col="r.isrc")} = {ISRC_NORM.format(col="i.isrc")}
                       AND r.rn = 1
            WHERE i.isrc IS NOT NULL"""
        )
    if args.artist_title:
        at_cols = {
            r[0]
            for r in con.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{args.artist_title}')"
            ).fetchall()
        }
        method_expr = (
            "coalesce(match_method, 'artist_title')"
            if "match_method" in at_cols
            else "'artist_title'"
        )
        con.execute(
            f"""INSERT INTO pairs
            SELECT mbid, isrc,
                   CASE match_method
                     WHEN 'isrc' THEN 0
                     WHEN 'artist_title_unique' THEN 1
                     WHEN 'artist_title_year' THEN 2
                     ELSE 3
                   END AS priority,
                   match_method
            FROM (
              SELECT DISTINCT CAST(mbid AS VARCHAR) AS mbid,
                     {ISRC_NORM.format(col="isrc")} AS isrc,
                     {method_expr} AS match_method
              FROM read_parquet('{args.artist_title}')
              WHERE isrc IS NOT NULL
            )"""
        )

    print(
        "match pairs by method:",
        con.execute("SELECT match_method, count(*) FROM pairs GROUP BY 1 ORDER BY 1").fetchall(),
        flush=True,
    )

    tcols = ", ".join(f"r.{t}" for t in TARGETS)
    con.execute(
        f"""COPY (
            SELECT mbid, match_method, {", ".join(TARGETS)}
            FROM (
              SELECT p.mbid, p.match_method, {tcols},
                     row_number() OVER (
                       PARTITION BY p.mbid ORDER BY p.priority, p.isrc
                     ) AS rn
              FROM pairs p
              JOIN rows r ON {ISRC_NORM.format(col="r.isrc")} = p.isrc
              WHERE r.rn = 1
            )
            WHERE rn = 1
        ) TO '{rows_path}' (FORMAT PARQUET)"""
    )
    con.close()

    t = pl.read_parquet(rows_path)
    print(f"recordings with Spotify targets: {t.height:,}", flush=True)
    print(t.group_by("match_method").len().sort("match_method"), flush=True)

    t = t.with_columns([pl.col(c).cast(pl.Float32) for c in TARGETS])
    ok = t.select([pl.col(c).is_finite() for c in TARGETS]).to_numpy().all(1)
    t = t.filter(pl.Series(ok))
    print(f"with all targets finite: {t.height:,}", flush=True)

    mbids = t["mbid"].to_list()
    methods = t["match_method"].to_list()
    tr = (
        pl.scan_parquet(args.tracks)
        .select(["mbid", "artist"])
        .collect()
        .filter(pl.col("mbid").is_in(mbids))
        .unique(subset=["mbid"], keep="first")
    )
    art = dict(zip(tr["mbid"].to_list(), tr["artist"].to_list()))
    artist = np.array([art.get(m, m) for m in mbids])

    parts = [
        (
            pl.scan_parquet(f"{args.ab}/lowlevel_numeric.parquet")
            .filter(pl.col("mbid").is_in(mbids))
            .select(["mbid"] + cols)
            .collect()
        )
    ]
    if args.ab_extra:
        parts.append(
            pl.scan_parquet(args.ab_extra)
            .filter(pl.col("mbid").is_in(mbids))
            .select(["mbid"] + cols)
            .collect()
        )
    ll = pl.concat(parts).unique(subset=["mbid"], keep="first")
    idx = {m: i for i, m in enumerate(ll["mbid"].to_list())}
    keep = [i for i, m in enumerate(mbids) if m in idx]
    mbids = [mbids[i] for i in keep]
    artist = artist[keep]
    methods = [methods[i] for i in keep]
    Y = t.select(TARGETS).to_numpy().astype(np.float32)[keep]
    X = ll.select(cols).to_numpy().astype(np.float32)[[idx[m] for m in mbids]]
    X = np.clip((X - mean) / std, -10.0, 10.0)
    X = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)
    print(f"wrote X {X.shape} Y {Y.shape}", flush=True)
    print(f"final rows by match_method: {dict(sorted(Counter(methods).items()))}", flush=True)

    np.savez_compressed(
        args.out,
        X=X,
        Y=Y,
        artist=artist,
        mbid=np.array(mbids),
        targets=np.array(TARGETS),
        match_method=np.array(methods),
    )
    print("->", args.out)


if __name__ == "__main__":
    main()
