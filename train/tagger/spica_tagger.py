"""Spica tagger: 377 low-level descriptors + 133 vector means -> six audio attributes.

Standalone inference, torch + safetensors only. Weights and preprocessing are in
``config.json``; each block is standardised here with the shipped mean/std.

    tagger = SpicaTagger.from_pretrained("rxavier/spica-tagger")
    out = tagger.score([{"features": [377 raw values], "vectors": [133 raw values]}, ...])
    # out: [n_tracks, 6] in config["targets"] order:
    # valence, energy, danceability, instrumentalness, acousticness, loudness

``liveness``, ``tempo`` and ``speechiness`` are intentionally omitted: they are
not used by Spica and transfer poorly (R² ~.33 / .24 / .65 in the 9-target model).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn


class Net(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, d_out),
        )

    def forward(self, x):
        return self.net(x)


class SpicaTagger:
    def __init__(self, config: dict, model: Net, device: str = "cpu"):
        self.config = config
        self.model = model.to(device).eval()
        self.device = device
        self.mean = torch.tensor(config["feature_mean"], dtype=torch.float32)
        self.std = torch.tensor(config["feature_std"], dtype=torch.float32)
        self.vector_mean = torch.tensor(config["vector_mean"], dtype=torch.float32)
        self.vector_std = torch.tensor(config["vector_std"], dtype=torch.float32)
        self.vector_columns = list(config["vector_columns"])
        self.clip = float(config.get("clip", 10.0))
        self.ym = torch.tensor(config["target_mean"], dtype=torch.float32)
        self.ys = torch.tensor(config["target_std"], dtype=torch.float32)
        self.targets = list(config["targets"])

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str = "cpu") -> SpicaTagger:
        path = Path(path)
        if not path.exists():
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(repo_id=str(path)))
        config = json.loads((path / "config.json").read_text())
        cfg = config["model"]
        model = Net(cfg["d_in"], cfg["d_out"], cfg["hidden"], cfg["dropout"])
        model.load_state_dict(load_file(path / "model.safetensors"))
        return cls(config, model, device=device)

    @torch.no_grad()
    def score(self, tracks: list[dict]) -> np.ndarray:
        """Each track is {"features": [...377 raw...], "vectors": [...133 raw...]}."""
        x = torch.tensor([t["features"] for t in tracks], dtype=torch.float32)
        v = torch.tensor([t["vectors"] for t in tracks], dtype=torch.float32)
        if x.shape[-1] != len(self.mean) or v.shape[-1] != len(self.vector_columns):
            raise ValueError("features/vectors do not match the model's input columns")
        x = torch.clamp((x - self.mean) / self.std, -self.clip, self.clip)
        v = torch.clamp((v - self.vector_mean) / self.vector_std, -self.clip, self.clip)
        x = torch.cat([x, v], dim=-1).to(self.device)
        y = self.model(x) * self.ys + self.ym
        return y.cpu().numpy()
