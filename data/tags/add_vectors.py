"""Join the AB vector means onto the Spotify tag table.

    python -m data.tags.add_vectors --tags tables/spotify_tags_250k.npz \
        --vectors ab/lowlevel_vectors.parquet \
        --out tables/spotify_tags_250k_vec133.npz

The values stay raw: the trainer standardises the block with train-split stats
and writes those stats into the checkpoint, which the published config carries.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

PREFIXES = (("mfcc", 13), ("gfcc", 13), ("barkbands", 27), ("erbbands", 40), ("melbands", 40))


def columns() -> list[str]:
    return [f"{name}_{i:02d}" for name, n in PREFIXES for i in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True, help="spotify_tags*.npz")
    ap.add_argument("--vectors", required=True, help="lowlevel_vectors.parquet")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = np.load(args.tags, allow_pickle=False)
    X, mbid = d["X"], d["mbid"]
    names = columns()
    vectors = pl.read_parquet(args.vectors, columns=["mbid", *names])
    order = pl.DataFrame({"mbid": mbid.tolist(), "_row": np.arange(len(mbid))})
    joined = order.join(vectors, on="mbid", how="left").sort("_row")
    block = joined.select(names).to_numpy().astype(np.float32)
    if np.isnan(block).any():
        missing = int(np.isnan(block).any(axis=1).sum())
        raise SystemExit(f"{missing} recording(s) have no vector block; refusing")

    out = Path(args.out)
    payload = {
        "X": np.concatenate([X.astype(np.float32), block], axis=1),
        "Y": d["Y"],
        "artist": d["artist"],
        "mbid": mbid,
        "targets": d["targets"],
        "vector_columns": np.array(names),
    }
    if "match_method" in d.files:
        payload["match_method"] = d["match_method"]
    np.savez(out, **payload)
    print(f"wrote {out}: {X.shape[0]:,} rows, {X.shape[1]} + {block.shape[1]} inputs")


if __name__ == "__main__":
    main()
