"""Build the Hugging Face model directory from a training checkpoint.

The released model uses the Essentia low-level features plus the year, with the
context transformer. Everything else the trainer can switch on — high-level
classifiers, artist id, genres, the anchor delta — is an ablation, not part of the
release, so its weights are dropped here rather than shipped as dead tensors.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

DROP = ("encoder.artist_emb.", "encoder.artist_net.", "encoder.genre_net.", "encoder.ab_net.")


def released_state(model_state: dict) -> dict:
    out = {}
    for key, value in model_state.items():
        if key.startswith(DROP):
            continue
        out[key] = value.contiguous()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prep", required=True, help="prepared arrays directory (meta.json)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a, meta = ckpt["args"], ckpt["meta"]
    low_dim = len(meta["lowlevel"]["columns"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    state = released_state(ckpt["model"])
    save_file(state, out / "model.safetensors")

    vec = meta.get("vectors") or {}
    vec_dim = len(vec.get("columns") or []) if a.get("use_vectors") else 0

    config = {
        "schema_version": meta["schema_version"],
        "model": {
            "d_model": a["d_model"],
            "hidden": a["hidden"],
            "ff": a.get("ff", 512),
            "layers": a.get("layers", 2),
            "nhead": a.get("nhead", 4),
            "dropout": a["dropout"],
            "year_dim": a.get("year_dim", 16),
            "low_dim": low_dim,
            "vector_dim": vec_dim,
            "n_ctx": 6,
        },
        "lowlevel_columns": meta["lowlevel"]["columns"],
        "lowlevel_mean": meta["lowlevel_mean"],
        "lowlevel_std": meta["lowlevel_std"],
        "vector_columns": vec.get("columns", []) if vec_dim else [],
        "vector_mean": vec.get("mean", []) if vec_dim else [],
        "vector_std": vec.get("std", []) if vec_dim else [],
        "year_mean": meta["year_mean"],
        "year_std": meta["year_std"],
        "feature_contract": {
            "lowlevel": f"{low_dim} Essentia numeric low-level descriptors, raw "
            "units, in lowlevel_columns order; standardised here",
            "vectors": (
                f"{vec_dim} Essentia vector means (mfcc, gfcc, barkbands, "
                "erbbands, melbands) in vector_columns order; standardised "
                "here. Absent vector_dim=0 models take lowlevel + year only."
            )
            if vec_dim
            else "not used by this model",
            "year": "earliest MusicBrainz official release year, 0 when unknown",
        },
    }
    (out / "config.json").write_text(json.dumps(config, indent=1))

    here = Path(__file__).parent
    shutil.copy(here / "spica_ranker.py", out / "spica_ranker.py")
    shutil.copy(here / "numpy_runner.py", out / "numpy_runner.py")
    shutil.copy(here / "README.md", out / "README.md")
    n = sum(v.numel() for v in state.values())
    print(
        f"wrote {out}: {len(state)} tensors, {n:,} parameters, "
        + ", ".join(sorted(p.name for p in out.iterdir()))
    )


if __name__ == "__main__":
    main()
