"""Pack a trained student into the Hugging Face model directory.

    python -m train.tagger.pack --checkpoint runs_tagger/spotify/student.pt \
        --meta prep/meta.json --results runs_tagger/spotify/results.json --out release/spica-tagger
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--meta", required=True, help="prep meta.json (feature schema)")
    ap.add_argument("--results", default=None, help="train_spotify results.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state, targets = ckpt["state"], list(ckpt["targets"])
    meta = json.loads(Path(args.meta).read_text())
    cols = [c[3:] for c in meta["lowlevel"]["columns"]]
    vector_columns = list(ckpt.get("vector_columns") or [])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, out / "model.safetensors")

    d_in = int(state["net.0.weight"].shape[1])
    hidden = int(state["net.0.weight"].shape[0])
    d_out = int(state["net.6.weight"].shape[0])
    expect = len(cols) + len(vector_columns)
    if d_in != expect:
        raise SystemExit(f"checkpoint takes {d_in} inputs, schema has {expect}")
    config = {
        "model": {
            "d_in": d_in,
            "d_out": d_out,
            "hidden": hidden,
            "dropout": float(ckpt["args"]["dropout"]),
        },
        "feature_columns": cols,
        "feature_mean": [float(v) for v in meta["lowlevel_mean"]],
        "feature_std": [float(v) for v in meta["lowlevel_std"]],
        "clip": 10.0,
        "targets": targets,
        "target_mean": [float(v) for v in ckpt["ym"]],
        "target_std": [float(v) for v in ckpt["ys"]],
        "label_source": "Spotify audio features (MusicBrainz ISRC match, with exact "
        "artist/title fallback), not human annotations",
        "feature_source": "AcousticBrainz low-level descriptors, CC0",
    }
    dropped = list(ckpt.get("dropped_targets") or [])
    if dropped:
        config["dropped_targets"] = dropped
    if vector_columns:
        config["vector_columns"] = vector_columns
        config["vector_mean"] = [float(v) for v in ckpt["vector_mean"]]
        config["vector_std"] = [float(v) for v in ckpt["vector_std"]]
    (out / "config.json").write_text(json.dumps(config, indent=1))
    shutil.copy(Path(__file__).parent / "spica_tagger.py", out / "spica_tagger.py")
    shutil.copy(Path(__file__).parent / "numpy_tagger.py", out / "numpy_tagger.py")

    rows = ""
    if args.results:
        res = json.loads(Path(args.results).read_text())["test"]
        for t in targets:
            m = res[t]
            rows += f"| {t} | {m['mae']:.3f} | {m['r2']:.3f} | {m['r']:.3f} |\n"
    readme = Path(__file__).parent / "MODEL_CARD.md"
    card = (
        readme.read_text()
        .replace("{{METRICS}}", rows)
        .replace("{{ROWS}}", str(len(cols)))
        .replace("{{TARGETS}}", str(len(targets)))
    )
    (out / "README.md").write_text(card)
    print(f"wrote {out}: {len(state)} tensors, {d_in} -> {hidden} -> {d_out}")


if __name__ == "__main__":
    main()
