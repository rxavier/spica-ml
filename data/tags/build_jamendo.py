"""Build the MTG-Jamendo expert-annotation table.

Runs on the desktop after the AcousticBrainz features for the Jamendo tracks are
downloaded (the `raw_30s/acousticbrainz` archives, ~1.3 GB, no audio):

    python -m data.tags.build_jamendo --features /path/jamendo \
        --annotations mca.tsv --meta prep/meta.json --out jamendo_tags.npz

Labels are the fraction of the three annotators who chose the positive class
(0, 1/3, 2/3, 1), so this source is soft too, on the same 0-1 scale as MSD. The
raw annotation file is the input; the clean file only keeps 3/3 agreement. Only
the taxonomies this source defines are unmasked; the rest are masked out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .axes import AXES, JAMENDO_TAXONOMY


def flatten(doc: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in doc.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "_"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = float(value)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text())
    cols = [c[3:] for c in meta["lowlevel"]["columns"]]
    mean = np.asarray(meta["lowlevel_mean"], dtype=np.float32)
    std = np.asarray(meta["lowlevel_std"], dtype=np.float32)

    root = Path(args.features)
    X, Y, M, artist, track = [], [], [], [], []
    skipped = 0
    for line in Path(args.annotations).read_text().splitlines()[1:]:
        f = line.split("\t")
        if len(f) < 6:
            continue
        track_id, artist_id, path = f[0], f[1], f[3]
        doc_path = root / (path[:-4] + ".json") if path.endswith(".mp3") else root / (path + ".json")
        if not doc_path.exists():
            skipped += 1
            continue
        doc = json.loads(doc_path.read_text())
        flat = flatten(doc)
        missing = [c for c in cols if c not in flat]
        if missing:
            skipped += 1
            continue
        labels: dict[str, float] = {}
        mask: dict[str, float] = {}
        for ann in f[5:]:
            if "---" not in ann:
                continue
            taxonomy, values = ann.split("---", 1)
            target = JAMENDO_TAXONOMY.get(taxonomy)
            if target is None:
                continue
            axis, positive = target
            votes = [v for v in values.split(",") if v]
            if not votes:
                continue
            mask[axis] = 1.0
            labels[axis] = sum(v == positive for v in votes) / len(votes)
        if not labels:
            continue
        X.append([flat[c] for c in cols])
        Y.append([labels.get(a, 0.0) for a in AXES])
        M.append([mask.get(a, 0.0) for a in AXES])
        artist.append(artist_id)
        track.append(track_id)

    X = np.asarray(X, dtype=np.float32)
    X = np.clip((X - mean) / std, -10.0, 10.0)
    X = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)
    Y = np.asarray(Y, dtype=np.float32)
    M = np.asarray(M, dtype=np.float32)
    print(f"tracks {len(X):,}  skipped {skipped:,}  masked axes {int(M.sum()):,}")
    np.savez_compressed(args.out, X=X, Y=Y, M=M, artist=np.asarray(artist),
                        source=np.array(["jamendo"] * len(X)),
                        mbid=np.asarray(track), axes=np.asarray(AXES))
    print("->", args.out)


if __name__ == "__main__":
    main()
