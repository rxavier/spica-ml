"""ONNX path: same model, no torch dependency, numpy preprocessing.

The graph takes the same seven inputs as the PyTorch module, with dynamic batch and
candidate axes; the context length is fixed at 6 (shorter contexts are masked and
padded). Parity with the PyTorch release is ~3e-6.

Usage::

    ranker = SpicaOnnx.from_pretrained("rxavier/spica-ranker")
    scores = ranker.score(context, candidates)     # numpy array
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


class SpicaOnnx:
    def __init__(self, config: dict, model_path: Path):
        self.config = config
        self.n_ctx = int(config["model"]["n_ctx"])
        self.high_dim = int(config["model"]["high_dim"])
        self.low_dim = int(config["model"]["low_dim"])
        self.low_mean = np.asarray(config["lowlevel_mean"], dtype=np.float32)
        self.low_std = np.asarray(config["lowlevel_std"], dtype=np.float32)
        self.year_mean = float(config["year_mean"])
        self.year_std = float(config["year_std"])
        self.sess = ort.InferenceSession(str(model_path),
                                         providers=["CPUExecutionProvider"])

    @classmethod
    def from_pretrained(cls, path: str | Path, filename: str = "onnx/ranker.onnx"):
        path = Path(path)
        if not path.exists():
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(repo_id=str(path)))
        config = json.loads((path / "config.json").read_text())
        return cls(config, path / filename)

    def _track(self, track: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        high = np.asarray(track["highlevel"], dtype=np.float32)
        low = np.asarray(track["lowlevel"], dtype=np.float32)
        low = np.clip((low - self.low_mean) / self.low_std, -10.0, 10.0)
        year = float(track.get("year") or 0.0)
        known = 1.0 if year > 0 else 0.0
        z = (year - self.year_mean) / self.year_std if year > 0 else 0.0
        return high, low, np.array([z, known], dtype=np.float32)

    def score(self, context: list[dict], candidates: list[dict]) -> np.ndarray:
        tracks = [self._track(t) for t in context][-self.n_ctx:]
        n = len(tracks)
        pad = self.n_ctx - n
        ctx_high = np.stack([t[0] for t in tracks] + [np.zeros(self.high_dim, np.float32)] * pad)
        ctx_low = np.stack([t[1] for t in tracks] + [np.zeros(self.low_dim, np.float32)] * pad)
        ctx_year = np.stack([t[2] for t in tracks] + [np.zeros(2, np.float32)] * pad)
        mask = np.array([True] * n + [False] * pad)
        cand = [self._track(t) for t in candidates]
        feed = {
            "ctx_high": ctx_high[None],
            "ctx_low": ctx_low[None],
            "ctx_year": ctx_year[None],
            "ctx_mask": mask[None],
            "cand_high": np.stack([c[0] for c in cand])[None],
            "cand_low": np.stack([c[1] for c in cand])[None],
            "cand_year": np.stack([c[2] for c in cand])[None],
        }
        return self.sess.run(None, feed)[0][0]
