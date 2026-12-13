"""Build the Spotify-target table: MBID, 377 low-level features, Spotify attributes.

ISRC join against GD-Studio/embeat_45m_spotify_tracks (no audio):

    python -m data.tags.build_spotify --embeat ~/embeat/data \
        --matched /tmp/matched_isrc.parquet --ab ~/spica-cache/ab \
        --meta prep/meta.json --tracks tracks.parquet --out spotify_tags.npz

Targets are Spotify's own model outputs (valence, energy, danceability,
instrumentalness, acousticness, speechiness, liveness) plus tempo and loudness.
Continuous, so the student regresses them rather than classifying vibes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeat", required=True, help="directory with the parquet shards")
    ap.add_argument("--matched", required=True, help="mbid,isrc parquet")
    ap.add_argument("--ab", default=str(Path.home() / "spica-cache" / "ab"))
    ap.add_argument(
        "--ab-extra", default=None, help="second lowlevel parquet (newly fetched MBIDs)"
    )
    ap.add_argument("--meta", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text())
    cols = [c[3:] for c in meta["lowlevel"]["columns"]]
    mean = np.asarray(meta["lowlevel_mean"], dtype=np.float32)
    std = np.asarray(meta["lowlevel_std"], dtype=np.float32)

    con = duckdb.connect()
    con.execute("SET threads=6")
    con.execute("SET memory_limit='11GB'")
    con.execute(f"SET temp_directory='{args.embeat}/tmp'")
    con.execute(f"""
        CREATE TABLE rows AS
        SELECT isrc, {", ".join(TARGETS)}, popularity,
               row_number() OVER (PARTITION BY isrc ORDER BY popularity DESC) AS rn
        FROM read_parquet('{args.embeat}/*.parquet')
        WHERE isrc IS NOT NULL AND length(isrc) >= 12
    """)
    con.execute(
        """
        CREATE TABLE t AS
        SELECT m.mbid, upper(regexp_replace(r.isrc, '[^A-Za-z0-9]', '', 'g')) AS isrc,
               r.valence, r.energy, r.danceability, r.instrumentalness, r.acousticness,
               r.speechiness, r.liveness, r.tempo, r.loudness
        FROM read_parquet(?) m
        JOIN rows r ON upper(regexp_replace(r.isrc, '[^A-Za-z0-9]', '', 'g'))
                   = upper(regexp_replace(m.isrc, '[^A-Za-z0-9]', '', 'g'))
        WHERE r.rn = 1
    """,
        [args.matched],
    )
    con.execute("""
        COPY (
            SELECT * EXCLUDE (isrc) FROM t
            QUALIFY row_number() OVER (PARTITION BY mbid ORDER BY isrc) = 1
        ) TO '/tmp/spica-spotify-rows.parquet' (FORMAT PARQUET)
    """)
    t = pl.read_parquet("/tmp/spica-spotify-rows.parquet")
    print(f"recordings with Spotify targets: {t.height:,}", flush=True)

    t = t.with_columns([pl.col(c).cast(pl.Float32) for c in TARGETS])
    ok = t.select([pl.col(c).is_finite() for c in TARGETS]).to_numpy().all(1)
    t = t.filter(pl.Series(ok))
    print(f"with all targets finite: {t.height:,}", flush=True)

    mbids = t["mbid"].to_list()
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
    Y = t.select(TARGETS).to_numpy().astype(np.float32)[keep]
    X = ll.select(cols).to_numpy().astype(np.float32)[[idx[m] for m in mbids]]
    X = np.clip((X - mean) / std, -10.0, 10.0)
    X = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)
    print(f"wrote X {X.shape} Y {Y.shape}", flush=True)

    np.savez_compressed(
        args.out, X=X, Y=Y, artist=artist, mbid=np.array(mbids), targets=np.array(TARGETS)
    )
    print("->", args.out)


if __name__ == "__main__":
    main()
