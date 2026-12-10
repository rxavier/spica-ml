"""Cold-start split, artist remap and the track-disjoint mask.

Artists are held out from the *candidate* side: a row is cold when its positive's
artist never appeared in training. The context is unrestricted, because a
listener always has history.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .. import config
from .dataset import SplitData, load_meta


def _digest(name: str) -> int:
    return int.from_bytes(hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest(), "big")


def heldout_artists(prep: Path | None = None, every: int = 10,
                    min_plays: int = 50) -> tuple[np.ndarray, dict]:
    """Boolean mask over artist ids; index 0 (OOV) is never held out."""
    prep = prep or config.PREP
    meta = load_meta(prep)
    names = json.loads((prep / "artists.json").read_text())["artists"]
    train = SplitData("train", prep)
    size = meta["n_artists"]
    counts = np.bincount(np.asarray(train.ctx_artist).ravel(), minlength=size)
    counts += np.bincount(np.asarray(train.pos_artist), minlength=size)
    mask = np.zeros(size, dtype=bool)
    for artist_id, name in enumerate(names, start=1):
        if counts[artist_id] >= min_plays and _digest(name) % every == 0:
            mask[artist_id] = True
    return mask, {
        "every": every,
        "min_plays": min_plays,
        "heldout_artists": int(mask.sum()),
        "vocab_artists": len(names),
        "heldout_train_plays": int(counts[mask].sum()),
    }


def build(prep: Path | None = None, splits=("val", "test"), every: int = 10) -> dict:
    prep = prep or config.PREP
    mask, stats = heldout_artists(prep, every=every)
    stats["splits"] = {}

    remap = np.arange(len(mask), dtype=np.int32)
    remap[mask] = 0
    np.save(prep / "artist_remap.i32.npy", remap)

    train = SplitData("train", prep)
    # size from the catalogue, not from train's largest index: a pool row that
    # only ever appears in val would otherwise be out of bounds here
    seen = np.zeros(int(load_meta(prep)["pool"]["rows"]), dtype=bool)
    seen[np.asarray(train.pos_pool)] = True
    train_ctx = np.asarray(train.ctx_pool).ravel()
    seen[train_ctx[train_ctx >= 0]] = True

    for split in splits:
        data = SplitData(split, prep)
        cold = mask[np.asarray(data.pos_artist)]
        np.save(prep / "splits" / split / "cold.npy", cold)
        disjoint = ~seen[np.asarray(data.pos_pool)]
        np.save(prep / "splits" / split / "track_disjoint.npy", disjoint)
        stats["splits"][split] = {
            "rows": len(cold),
            "cold_rows": int(cold.sum()),
            "cold_frac": float(cold.mean()),
            "track_disjoint_rows": int(disjoint.sum()),
        }
        print(f"{split}: {cold.sum()} cold, {disjoint.sum()} unseen-track of {len(cold)}")
    (prep / "cold_split.json").write_text(json.dumps(stats, indent=1))
    return stats


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", default=None)
    ap.add_argument("--every", type=int, default=10)
    args = ap.parse_args()
    build(Path(args.prep) if args.prep else None, every=args.every)
