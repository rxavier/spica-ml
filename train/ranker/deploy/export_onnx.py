"""Re-export the released model as a single self-contained ONNX file.

Run against a packed model directory (the same one uploaded to the Hub)::

    python -m train.ranker.deploy.export_onnx --packed <dir> --out <dir>

Writes ``<out>/ranker.onnx`` with the weights embedded, opset 17, dynamic batch and
candidate axes, and checks onnxruntime against the PyTorch module.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .spica_ranker import SpicaRanker

ORDER = ("ctx_low", "ctx_year", "ctx_mask", "cand_low", "cand_year")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packed", required=True, help="packed model directory")
    ap.add_argument("--out", required=True, help="destination directory")
    args = ap.parse_args()

    ranker = SpicaRanker.from_pretrained(args.packed, device="cpu")
    model = ranker.model.eval()
    cfg = ranker.config["model"]
    low, n_ctx = cfg["low_dim"], cfg["n_ctx"]

    g = torch.Generator().manual_seed(0)
    inputs = {
        "ctx_low": torch.randn(2, n_ctx, low, generator=g),
        "ctx_year": torch.randn(2, n_ctx, 2, generator=g),
        "ctx_mask": torch.ones(2, n_ctx, dtype=torch.bool),
        "cand_low": torch.randn(2, 11, low, generator=g),
        "cand_year": torch.randn(2, 11, 2, generator=g),
    }
    inputs["ctx_mask"][1, 4:] = False
    dynamic = {k: {0: "batch"} for k in ORDER}
    for k in ("cand_low", "cand_year"):
        dynamic[k][1] = "candidates"
    dynamic["logits"] = {0: "batch", 1: "candidates"}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, tuple(inputs[k] for k in ORDER), str(out / "ranker.onnx"),
                      input_names=list(ORDER), output_names=["logits"],
                      opset_version=17, dynamic_axes=dynamic, dynamo=False)

    with torch.no_grad():
        ref = model(*[inputs[k] for k in ORDER]).numpy()
    sess = ort.InferenceSession(str(out / "ranker.onnx"),
                                providers=["CPUExecutionProvider"])
    got = sess.run(None, {k: v.numpy() for k, v in inputs.items()})[0]
    err = float(np.abs(ref - got).max())
    size = (out / "ranker.onnx").stat().st_size
    print(f"wrote {out / 'ranker.onnx'} ({size:,} bytes), "
          f"torch vs onnx max abs err {err:.2e}")
    if err > 1e-4:
        raise SystemExit("ONNX parity check failed")


if __name__ == "__main__":
    main()
