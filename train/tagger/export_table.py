"""Export the training table as parquet for the HF dataset.

    python -m train.tagger.export_table --data spotify_tags.npz --seed 0 --out /tmp/spica-tags

Writes ``tracks.parquet`` (mbid, artist, split, the nine targets and the 377
standardised features) and ``meta.json`` (column order, standardisation, counts).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from train.common.splits import split_by_artist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--meta", required=True, help="prep meta.json (feature schema)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = np.load(args.data, allow_pickle=False)
    X, Y, mbid, artist = d["X"], d["Y"], d["mbid"], d["artist"]
    targets = [str(t) for t in d["targets"]]
    meta = json.loads(Path(args.meta).read_text())
    cols = [c[3:] for c in meta["lowlevel"]["columns"]]
    match_method = d["match_method"] if "match_method" in d.files else None

    tr, va, _ = split_by_artist(artist, args.seed)
    split = np.where(tr, "train", np.where(va, "val", "test"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = {"mbid": mbid, "artist": artist, "split": split}
    if match_method is not None:
        data["match_method"] = match_method
    data |= {t: Y[:, j] for j, t in enumerate(targets)}
    data |= {c: X[:, j] for j, c in enumerate(cols)}
    frame = pl.DataFrame(data)
    frame.write_parquet(out / "tracks.parquet", compression="zstd")

    meta_out = {
        "rows": len(frame),
        "targets": targets,
        "feature_columns": cols,
        "feature_standardisation": {
            "scaling": meta.get("lowlevel_scaling"),
            "mean": [float(v) for v in meta["lowlevel_mean"]],
            "std": [float(v) for v in meta["lowlevel_std"]],
            "clip": 10.0,
            "note": "features in tracks.parquet are already (raw - mean) / std, clipped",
        },
        "split": {"by": "artist", "seed": args.seed, "fractions": [0.8, 0.1, 0.1]},
        "label_source": "Spotify audio features via GD-Studio/embeat_45m_spotify_tracks, "
        "joined to MusicBrainz recordings by ISRC, then exact artist/title for remaining "
        "AcousticBrainz recordings (unique keys, or ambiguous keys with an exact release-year "
        "match)",
    }
    if match_method is not None:
        by_split = {
            name: dict(
                sorted(Counter(str(m) for m, s in zip(match_method, split) if s == name).items())
            )
            for name in ("train", "val", "test")
        }
        meta_out["match_methods"] = {
            "column": "match_method",
            "counts": dict(sorted(Counter(str(m) for m in match_method).items())),
            "by_split": by_split,
            "definitions": {
                "isrc": "MusicBrainz ISRC map -> embeat ISRC",
                "artist_title_unique": "exact normalised artist/title key unique in MusicBrainz",
                "artist_title_year": "exact artist/title key shared by recordings, gated by "
                "embeat release_year == MusicBrainz recording year",
            },
        }
    (out / "meta.json").write_text(json.dumps(meta_out, indent=1))
    print(f"wrote {out}: {len(frame):,} rows, {len(cols)} features, {len(targets)} targets")
    if match_method is not None:
        print(f"match methods: {meta_out['match_methods']['counts']}")


if __name__ == "__main__":
    main()
