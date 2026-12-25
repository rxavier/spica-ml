"""Spica tagger in numpy: 510 features -> six Spotify attributes, no torch.

Reads ``config.json`` and ``model.safetensors`` from a directory (or a Hugging Face
repo id, downloaded on first use). The forward pass is the same MLP as the torch
module: linear, GELU, linear, GELU, linear, then the target scaling. Output
columns follow ``config["targets"]`` (six targets; liveness/tempo/speechiness are
intentionally omitted as not relevant to Spica and weak in metrics).

    tagger = SpicaTagger.load("rxavier/spica-tagger")
    out = tagger.score([{"features": [377 raw values], "vectors": [133 raw values]}, ...])
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

_EPS = 1e-5
_SQRT2 = np.float32(np.sqrt(2.0))


def load_safetensors(path: str | Path) -> dict[str, np.ndarray]:
    """Read a safetensors file into float32 arrays, stdlib only."""
    raw = Path(path).read_bytes()
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len])
    base = 8 + header_len
    out: dict[str, np.ndarray] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        if meta["dtype"] != "F32":
            raise ValueError(f"{path}: {name} is {meta['dtype']}, expected F32")
        out[name] = np.frombuffer(raw[base + start : base + end], dtype=np.float32).reshape(
            meta["shape"]
        )
    return out


def _erf(x: np.ndarray) -> np.ndarray:
    """erf(x / sqrt 2), Abramowitz-Stegun 7.1.26 (max error < 5e-7)."""
    a = np.abs(x)
    a /= _SQRT2
    t = a * np.float32(0.3275911)
    t += 1.0
    np.divide(1.0, t, out=t)
    y = t * np.float32(1.061405429)
    y -= np.float32(1.453152027)
    y *= t
    y += np.float32(1.421413741)
    y *= t
    y -= np.float32(0.284496736)
    y *= t
    y += np.float32(0.254829592)
    y *= t
    e = a * a
    np.negative(e, out=e)
    np.exp(e, out=e)
    y *= e
    np.subtract(1.0, y, out=y)
    np.copysign(y, x, out=y)
    return y


def _gelu(x: np.ndarray) -> np.ndarray:
    """Exact GELU: 0.5 x (1 + erf(x / sqrt 2))."""
    y = _erf(x)
    y += 1.0
    y *= x
    y *= 0.5
    return y


class SpicaTagger:
    def __init__(self, config: dict, weights: dict[str, np.ndarray]):
        self.config = config
        self.weights = weights
        self.mean = np.asarray(config["feature_mean"], dtype=np.float32)
        self.std = np.asarray(config["feature_std"], dtype=np.float32)
        self.vector_mean = np.asarray(config["vector_mean"], dtype=np.float32)
        self.vector_std = np.asarray(config["vector_std"], dtype=np.float32)
        self.vector_columns = list(config["vector_columns"])
        self.clip = float(config.get("clip", 10.0))
        self.ym = np.asarray(config["target_mean"], dtype=np.float32)
        self.ys = np.asarray(config["target_std"], dtype=np.float32)
        self.targets = list(config["targets"])

    @classmethod
    def load(cls, directory: str | Path) -> SpicaTagger:
        directory = Path(directory)
        if not directory.exists():
            from huggingface_hub import snapshot_download

            directory = Path(snapshot_download(repo_id=str(directory)))
        config = json.loads((directory / "config.json").read_text())
        return cls(config, load_safetensors(directory / "model.safetensors"))

    def _linear(self, x: np.ndarray, name: str) -> np.ndarray:
        w = self.weights[f"net.{name}.weight"]
        b = self.weights[f"net.{name}.bias"]
        return x @ w.T + b

    def score(self, tracks: list[dict]) -> np.ndarray:
        """Each track is {"features": [...377 raw...], "vectors": [...133 raw...]}."""
        x = np.asarray([t["features"] for t in tracks], dtype=np.float32)
        v = np.asarray([t["vectors"] for t in tracks], dtype=np.float32)
        if x.shape[-1] != len(self.mean) or v.shape[-1] != len(self.vector_columns):
            raise ValueError("features/vectors do not match the model's input columns")
        x = np.clip((x - self.mean) / self.std, -self.clip, self.clip)
        v = np.clip((v - self.vector_mean) / self.vector_std, -self.clip, self.clip)
        x = np.concatenate([x, v], axis=-1)
        h = _gelu(self._linear(x, "0"))
        h = _gelu(self._linear(h, "3"))
        y = self._linear(h, "6")
        return (y * self.ys + self.ym).astype(np.float32)
