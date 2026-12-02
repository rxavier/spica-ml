"""Freeze a trained checkpoint into a self-contained TorchScript artifact.

The artifact is the deployable artifact Spica needs: TorchScript weights plus a
vocabulary/schema JSON that pins the feature definition used in training.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from . import config
from .data.dataset import load_meta
from .models.ranker import Ranker
from .train import build_model


def load_model(checkpoint: Path, device: str = "cpu") -> Ranker:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = build_model(SimpleNamespace(**ckpt["args"]), ckpt["meta"])
    try:
        model.load_state_dict(ckpt["model"])
    except RuntimeError as exc:
        raise SystemExit(
            "checkpoint does not match the current architecture "
            "(the context transformer was removed); retrain it with this code.\n"
            f"{exc}"
        ) from exc
    model.eval()
    return model


def vocabulary(meta: dict) -> dict:
    artists = json.loads((config.PREP / "artists.json").read_text())["artists"]
    return {
        "schema_version": meta["schema_version"],
        "ab_names": meta["ab_names"],
        "ab_dim": len(meta["ab_names"]),
        "artists": artists,
        "artist_oov_id": 0,
        "genres": meta["genres"],
        "n_genres": meta["n_genres"],
        "genre_bitmap_bytes": config.GENRE_BYTES,
        "genre_flag_has": config.GENRE_FLAG_HAS,
        "genre_flag_other": config.GENRE_FLAG_OTHER,
        "year_mean": meta["year_mean"],
        "year_std": meta["year_std"],
        "n_ctx": config.N_CTX,
        "artist_normalizer": "lowercase; [^a-z0-9]+ -> ' '; strip; then trim",
        "genre_normalizer": "lowercase; strip",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None, help="defaults to the newest run's best.pt")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    checkpoint = Path(args.checkpoint) if args.checkpoint else config.run_dir("main") / "best.pt"
    out = Path(args.out) if args.out else checkpoint.parent / "artifact"
    out.mkdir(parents=True, exist_ok=True)

    model = load_model(checkpoint)
    meta = load_meta()
    ll_dim = len(meta["lowlevel"]["columns"])
    model.eval()
    scripted = torch.jit.script(model)

    generator = torch.Generator().manual_seed(0)
    sample = (
        torch.rand(4, config.N_CTX, config.AB_DIM, generator=generator),
        torch.randint(0, 1000, (4, config.N_CTX), generator=generator),
        torch.randn(4, config.N_CTX, 2, generator=generator),
        (torch.rand(4, config.N_CTX, config.N_GENRES + 2, generator=generator) > 0.9).float(),
        torch.randn(4, config.N_CTX, ll_dim, generator=generator),
    )
    cand = (
        torch.rand(4, 16, config.AB_DIM, generator=generator),
        torch.randint(0, 1000, (4, 16), generator=generator),
        torch.randn(4, 16, 2, generator=generator),
        (torch.rand(4, 16, config.N_GENRES + 2, generator=generator) > 0.9).float(),
        torch.randn(4, 16, ll_dim, generator=generator),
    )
    mask = torch.ones(4, config.N_CTX, dtype=torch.bool)
    mask[:, 4:] = False
    with torch.no_grad():
        expected = model(*sample, mask, *cand)
        actual = scripted(*sample, mask, *cand)
    max_err = float((expected - actual).abs().max())
    if max_err > 1e-4:
        raise SystemExit(f"TorchScript parity check failed: {max_err}")

    torch.jit.save(scripted, out / "ranker.ts.pt")
    (out / "vocab.json").write_text(json.dumps(vocabulary(meta), indent=1))
    (out / "artifact.json").write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "torchscript_parity_max_abs_err": max_err,
                "inputs": [
                    "ctx_ab [B,6,71] float32",
                    "ctx_artist [B,6] int64",
                    "ctx_year [B,6,2] float32 (standardised year, known flag)",
                    "ctx_genre [B,6,514] float32 multi-hot + flags",
                    f"ctx_lowlevel [B,6,{ll_dim}] float32 (standardised)",
                    "ctx_mask [B,6] bool",
                    "cand_ab [B,N,71] float32",
                    "cand_artist [B,N] int64",
                    "cand_year [B,N,2] float32 (standardised year, known flag)",
                    "cand_genre [B,N,514] float32 multi-hot + flags",
                    f"cand_lowlevel [B,N,{ll_dim}] float32 (standardised)",
                ],
                "output": "logits [B,N] float32 (softmax over N for the ranking)",
            },
            indent=1,
        )
    )
    print(f"artifact written to {out} (parity err {max_err:.2e})")


if __name__ == "__main__":
    main()
