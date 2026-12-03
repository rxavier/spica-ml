"""Build the Hugging Face model directory from a training checkpoint.

Writes only what the model repo should hold: weights in safetensors, the config the
inference code reads, the inference code itself, and the model card.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file


def metrics_for(run: Path) -> dict:
    out = {}
    for name in ("results.json", "library.json", "successors.json"):
        path = run / name
        if path.exists():
            out[name.replace(".json", "")] = json.loads(path.read_text())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prep", required=True, help="prepared arrays directory (meta.json)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a, meta = ckpt["args"], ckpt["meta"]
    ll_dim = len(meta["lowlevel"]["columns"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    state = {k: v.contiguous() for k, v in ckpt["model"].items()}
    save_file(state, out / "model.safetensors")

    config = {
        "schema_version": meta["schema_version"],
        "n_ctx": 6,
        "ab_dim": 71,
        "n_genres": 512,
        "n_artists": meta["n_artists"],
        "model": {
            "d_model": a["d_model"],
            "hidden": a["hidden"],
            "ff": a.get("ff", 512),
            "layers": a.get("layers", 2),
            "nhead": a.get("nhead", 4),
            "artist_dim": a["artist_dim"],
            "year_dim": a.get("year_dim", 16),
            "dropout": a["dropout"],
            "use_transformer": bool(a.get("context_transformer")),
            "use_ab": not a.get("no_ab", False),
            "use_artist": not a.get("no_artist", False),
            "use_year": not a.get("no_year", False),
            "use_genre": not a.get("no_genre", False),
            "use_lowlevel": not a.get("no_lowlevel", False),
            "lowlevel_dim": ll_dim,
            "use_context": not (a.get("null_context") or a.get("no_context")),
            "use_delta": bool(a.get("anchor_delta", False)),
            "delta_dim": 71 + ll_dim,
        },
        "ab_names": meta["ab_names"],
        "lowlevel_columns": meta["lowlevel"]["columns"],
        "lowlevel_mean": meta["lowlevel_mean"],
        "lowlevel_std": meta["lowlevel_std"],
        "year_mean": meta["year_mean"],
        "year_std": meta["year_std"],
        "genres": meta["genres"],
        "artists": json.loads((Path(args.prep) / "artists.json").read_text())["artists"],
        "artist_oov_id": 0,
        "feature_contract": {
            "ab": "71 AcousticBrainz high-level classifier probabilities, in ab_names order",
            "lowlevel": f"{ll_dim} numeric AcousticBrainz low-level descriptors, raw units, "
                         "in lowlevel_columns order",
            "year": "earliest MusicBrainz official release year, 0 when unknown",
            "genre": "optional 65-byte bitmap (512 little-endian bits + 2 flags)",
            "artist": "optional normalised name, lowercase, [^a-z0-9]+ -> single space",
        },
        "training": {
            "run": Path(args.checkpoint).parent.name,
            "sources": meta["pool"].get("sources"),
        },
        "metrics": metrics_for(Path(args.checkpoint).parent),
    }
    (out / "config.json").write_text(json.dumps(config, indent=1))

    here = Path(__file__).parent
    shutil.copy(here / "spica_ranker.py", out / "spica_ranker.py")
    shutil.copy(here / "README.md", out / "README.md")
    print(f"wrote {out}: "
          + ", ".join(sorted(p.name for p in out.iterdir())))


if __name__ == "__main__":
    main()
