"""Spica next-track ranker: the released model, and nothing else.

One file plus ``model.safetensors`` and ``config.json`` is enough to score
candidates. The checkpoint uses the Essentia low-level features, the 133-dim
timbre vector block and the release year; it has a context transformer and no
optional branches, so there are no feature flags here either.

A track is a dict::

    {"lowlevel": [...377 floats], "vectors": [...133 floats], "year": 1998}

``lowlevel`` are the numeric low-level descriptors published by AcousticBrainz,
and ``vectors`` are the Essentia vector means (mfcc, gfcc, barkbands, erbbands,
melbands), both in raw units — they are standardised here with the mean and
standard deviation shipped in ``config.json``. ``vectors`` is required when the
model's ``vector_dim`` is non-zero. ``year`` is the earliest official MusicBrainz
release year, ``0`` when unknown.

Usage::

    ranker = SpicaRanker.from_pretrained("rxavier/spica-ranker")
    scores = ranker.score(context=[track_a, track_b], candidates=[...])
    best = candidates[int(scores.argmax())]
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    """Every shape the constructor needs, from config.json's model block."""

    d_model: int = 256
    hidden: int = 256
    ff: int = 512
    layers: int = 2
    nhead: int = 4
    dropout: float = 0.1
    year_dim: int = 16
    low_dim: int = 377
    vector_dim: int = 0
    n_ctx: int = 6


class TrackEncoder(nn.Module):
    """One track -> one d_model vector; the same weights for every position."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.lowlevel_net = nn.Sequential(
            nn.Linear(cfg.low_dim, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.LayerNorm(cfg.hidden),
        )
        self.year_net = nn.Sequential(nn.Linear(2, cfg.year_dim), nn.GELU())
        self.vector_dim = int(cfg.vector_dim)
        if self.vector_dim:
            self.vectors_net = nn.Sequential(
                nn.Linear(self.vector_dim, cfg.hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.LayerNorm(cfg.hidden),
            )
        width = cfg.hidden + cfg.year_dim + (cfg.hidden if self.vector_dim else 0)
        self.proj = nn.Sequential(
            nn.Linear(width, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.out_dim = cfg.d_model

    def forward(self, lowlevel, year, vectors=None):
        parts = [self.lowlevel_net(lowlevel)]
        if self.vector_dim:
            if vectors is None:
                raise ValueError("this model needs the vector block")
            parts.append(self.vectors_net(vectors))
        parts.append(self.year_net(year))
        return self.proj(torch.cat(parts, dim=-1))


class Ranker(nn.Module):
    """Shared track encoder, context transformer, candidate score head."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.encoder = TrackEncoder(cfg)
        d = cfg.d_model
        self.d_model = d
        self.pos_emb = nn.Embedding(cfg.n_ctx, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.nhead,
            dim_feedforward=cfg.ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.ctx_enc = nn.TransformerEncoder(
            layer, num_layers=cfg.layers, enable_nested_tensor=False
        )
        self.ctx_norm = nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, cfg.nhead, dropout=cfg.dropout, batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        self.head = nn.Sequential(
            nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(d, 1)
        )

    def encode_tracks(self, lowlevel, year, vectors=None):
        shape = list(lowlevel.shape[:-1])
        flat = self.encoder(
            lowlevel.reshape(-1, lowlevel.shape[-1]),
            year.reshape(-1, year.shape[-1]),
            None if vectors is None else vectors.reshape(-1, vectors.shape[-1]),
        )
        return flat.reshape(shape + [self.d_model])

    def encode_context(self, ctx_low, ctx_year, ctx_mask, ctx_vectors=None):
        ctx = self.encode_tracks(ctx_low, ctx_year, ctx_vectors)
        ctx = ctx + self.pos_emb.weight[: ctx.shape[1]].unsqueeze(0)
        ctx = self.ctx_enc(ctx, src_key_padding_mask=~ctx_mask)
        ctx = self.ctx_norm(ctx)
        weights = ctx_mask.to(ctx.dtype)
        summary = (ctx * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp(min=1.0)
        return ctx, summary

    def score(self, summary, cand, ctx, ctx_mask):
        attended, _ = self.cross(cand, ctx, ctx, key_padding_mask=~ctx_mask, need_weights=False)
        cand = self.cross_norm(cand + attended)
        context = summary.unsqueeze(1).expand_as(cand)
        return self.head(torch.cat([cand, context, cand * context], dim=-1)).squeeze(-1)

    def forward(
        self, ctx_low, ctx_year, ctx_mask, cand_low, cand_year, ctx_vectors=None, cand_vectors=None
    ):
        ctx, summary = self.encode_context(ctx_low, ctx_year, ctx_mask, ctx_vectors)
        cand = self.encode_tracks(cand_low, cand_year, cand_vectors)
        return self.score(summary, cand, ctx, ctx_mask)


def year_features(year: torch.Tensor, mean: float, std: float) -> torch.Tensor:
    """[..., 2]: standardised year and a known flag; 0 is the missing sentinel."""
    known = (year > 0).float()
    z = torch.where(year > 0, (year - mean) / std, torch.zeros_like(year))
    return torch.stack([z, known], dim=-1)


class SpicaRanker:
    """Loaded checkpoint plus the preprocessing the training pipeline used."""

    def __init__(self, model: Ranker, config: dict, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.config = config
        self.device = device
        self.low_mean = torch.tensor(config["lowlevel_mean"], dtype=torch.float32)
        self.low_std = torch.tensor(config["lowlevel_std"], dtype=torch.float32)
        self.year_mean = float(config["year_mean"])
        self.year_std = float(config["year_std"])
        self.n_ctx = int(config["model"]["n_ctx"])
        self.low_dim = int(config["model"]["low_dim"])
        self.vec_dim = int(config["model"].get("vector_dim", 0))
        if self.vec_dim:
            self.vec_mean = torch.tensor(config["vector_mean"], dtype=torch.float32)
            self.vec_std = torch.tensor(config["vector_std"], dtype=torch.float32)

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str = "cpu") -> SpicaRanker:
        """Load from a local directory or a Hugging Face repo id."""
        path = Path(path)
        if not path.exists():
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(repo_id=str(path)))
        config = json.loads((path / "config.json").read_text())
        cfg = ModelConfig(**config["model"])
        model = Ranker(cfg)
        model.load_state_dict(load_file(path / "model.safetensors"))
        return cls(model, config, device=device)

    def _track(self, track: dict) -> dict:
        low = torch.tensor(track["lowlevel"], dtype=torch.float32)
        low = torch.clamp((low - self.low_mean) / self.low_std, -10.0, 10.0)
        year = torch.tensor([float(track.get("year") or 0.0)], dtype=torch.float32)
        out = {
            "lowlevel": low,
            "year": year_features(year, self.year_mean, self.year_std)[0],
        }
        if self.vec_dim:
            vec = track.get("vectors")
            if vec is None:
                raise ValueError(
                    "this model was trained with the vector block; pass 'vectors' for every track"
                )
            v = torch.tensor(vec, dtype=torch.float32)
            out["vectors"] = torch.clamp((v - self.vec_mean) / self.vec_std, -10.0, 10.0)
        return out

    def _context(self, context: list[dict]) -> dict:
        tracks = [self._track(t) for t in context][-self.n_ctx :]
        n = len(tracks)
        pad = self.n_ctx - n
        low = [t["lowlevel"] for t in tracks] + [torch.zeros(self.low_dim)] * pad
        year = [t["year"] for t in tracks] + [torch.zeros(2)] * pad
        out = {
            "low": torch.stack(low),
            "year": torch.stack(year),
            "mask": torch.tensor([True] * n + [False] * pad),
        }
        if self.vec_dim:
            vec = [t["vectors"] for t in tracks] + [torch.zeros(self.vec_dim)] * pad
            out["vectors"] = torch.stack(vec)
        return out

    @torch.no_grad()
    def score(self, context: list[dict], candidates: list[dict]) -> torch.Tensor:
        """Logits per candidate; softmax over them is the ranking distribution."""
        ctx = self._context(context)
        cand = [self._track(t) for t in candidates]
        dev = self.device
        ctx_low = ctx["low"].unsqueeze(0).to(dev)
        mask = ctx["mask"].unsqueeze(0).to(dev)
        ctx_enc, summary = self.model.encode_context(
            ctx_low,
            ctx["year"].unsqueeze(0).to(dev),
            mask,
            ctx["vectors"].unsqueeze(0).to(dev) if "vectors" in ctx else None,
        )
        cand_low = torch.stack([c["lowlevel"] for c in cand]).unsqueeze(0).to(dev)
        cand_year = torch.stack([c["year"] for c in cand]).unsqueeze(0).to(dev)
        cand_vec = (
            torch.stack([c["vectors"] for c in cand]).unsqueeze(0).to(dev) if self.vec_dim else None
        )
        emb = self.model.encode_tracks(cand_low, cand_year, cand_vec)
        return self.model.score(summary, emb, ctx_enc, mask).squeeze(0).cpu()
