"""Spica next-track ranker: model and preprocessing, standalone.

One model, no training dependencies: this file plus ``model.safetensors`` and
``config.json`` is enough to score candidates.

A track is described by the AcousticBrainz feature contract:

    ab        71 floats   high-level classifier probabilities
    lowlevel  442 floats  numeric low-level descriptors (raw; normalised here)
    year      int         MusicBrainz earliest release year, 0 = unknown
    artist    str | int   optional; this checkpoint ignores it
    genre     bytes[65]   optional; this checkpoint ignores it

The checkpoint released here was trained with artist and genre disabled and the
context transformer enabled, so those two inputs are accepted and unused. They are
kept in the interface because the feature schema is shared with future checkpoints.

Usage::

    ranker = SpicaRanker.from_pretrained("rxavier/spica-ranker")
    scores = ranker.score(context=[track_a, track_b], candidates=[...])
    best = candidates[int(scores.argmax())]
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from torch import nn

N_CTX = 6
AB_DIM = 71
N_GENRES = 512
GENRE_BYTES = N_GENRES // 8
GENRE_FLAG = GENRE_BYTES
GENRE_STRIDE = GENRE_BYTES + 1
GENRE_FLAG_HAS = 1
GENRE_FLAG_OTHER = 2
GENRE_DIM = N_GENRES + 2


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 256
    hidden: int = 256
    artist_dim: int = 64
    year_dim: int = 16
    dropout: float = 0.1
    use_transformer: bool = True
    layers: int = 2
    nhead: int = 4
    ff: int = 512
    use_ab: bool = True
    use_artist: bool = False
    use_year: bool = True
    use_genre: bool = False
    use_lowlevel: bool = True
    lowlevel_dim: int = 442
    use_context: bool = True
    use_delta: bool = False
    delta_dim: int = AB_DIM + 442


class TrackEncoder(nn.Module):
    """One track -> one d_model vector; the same weights for every position."""

    def __init__(self, cfg: ModelConfig, n_artists: int):
        super().__init__()
        self.use_ab = cfg.use_ab
        self.use_artist = cfg.use_artist
        self.use_year = cfg.use_year
        self.use_genre = cfg.use_genre
        self.use_lowlevel = cfg.use_lowlevel

        self.ab_net = nn.Sequential(
            nn.Linear(AB_DIM, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden), nn.GELU(), nn.LayerNorm(cfg.hidden),
        )
        self.artist_emb = nn.Embedding(n_artists, cfg.artist_dim, padding_idx=0)
        self.artist_net = nn.Sequential(nn.Linear(cfg.artist_dim, cfg.artist_dim), nn.GELU())
        self.year_net = nn.Sequential(nn.Linear(2, cfg.year_dim), nn.GELU())
        self.genre_net = nn.Sequential(
            nn.Linear(GENRE_DIM, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.LayerNorm(cfg.hidden),
        )
        self.lowlevel_net = nn.Sequential(
            nn.Linear(cfg.lowlevel_dim, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.LayerNorm(cfg.hidden),
        )
        in_dim = (
            (cfg.hidden if cfg.use_ab else 0)
            + (cfg.hidden if cfg.use_lowlevel else 0)
            + (cfg.artist_dim if cfg.use_artist else 0)
            + (cfg.year_dim if cfg.use_year else 0)
            + (cfg.hidden if cfg.use_genre else 0)
        )
        self.proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model), nn.LayerNorm(cfg.d_model), nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.out_dim = cfg.d_model

    def forward(self, ab, artist, year, genre, lowlevel):
        parts = []
        if self.use_ab:
            parts.append(self.ab_net(ab))
        if self.use_lowlevel:
            parts.append(self.lowlevel_net(lowlevel))
        if self.use_artist:
            parts.append(self.artist_net(self.artist_emb(artist)))
        if self.use_year:
            parts.append(self.year_net(year))
        if self.use_genre:
            parts.append(self.genre_net(genre))
        return self.proj(torch.cat(parts, dim=-1))


class Ranker(nn.Module):
    """Shared track encoder, context summary, candidate score head."""

    def __init__(self, cfg: ModelConfig, n_artists: int, n_ctx: int = N_CTX):
        super().__init__()
        self.encoder = TrackEncoder(cfg, n_artists)
        d = self.encoder.out_dim
        self.d_model = d
        self.use_context = cfg.use_context
        self.use_transformer = cfg.use_transformer
        self.use_delta = cfg.use_delta
        if cfg.use_transformer:
            self.pos_emb = nn.Embedding(n_ctx, d)
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=cfg.nhead, dim_feedforward=cfg.ff, dropout=cfg.dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.ctx_enc = nn.TransformerEncoder(layer, num_layers=cfg.layers,
                                                 enable_nested_tensor=False)
            self.ctx_norm = nn.LayerNorm(d)
            self.cross = nn.MultiheadAttention(d, cfg.nhead, dropout=cfg.dropout,
                                               batch_first=True)
            self.cross_norm = nn.LayerNorm(d)
        if cfg.use_delta:
            self.delta_net = nn.Sequential(
                nn.Linear(cfg.delta_dim, d), nn.GELU(), nn.LayerNorm(d)
            )
        self.head = nn.Sequential(
            nn.Linear((4 if cfg.use_delta else 3) * d, d), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(d, 1),
        )

    def encode_tracks(self, ab, artist, year, genre, lowlevel):
        shape = list(ab.shape[:-1])
        flat = self.encoder(
            ab.reshape(-1, ab.shape[-1]), artist.reshape(-1),
            year.reshape(-1, year.shape[-1]), genre.reshape(-1, genre.shape[-1]),
            lowlevel.reshape(-1, lowlevel.shape[-1]),
        )
        return flat.reshape(shape + [self.d_model])

    def encode_context(self, ctx_ab, ctx_artist, ctx_year, ctx_genre, ctx_lowlevel,
                       ctx_mask):
        ctx = self.encode_tracks(ctx_ab, ctx_artist, ctx_year, ctx_genre, ctx_lowlevel)
        if not self.use_context:
            return ctx, torch.zeros(ctx.shape[0], ctx.shape[2], device=ctx.device,
                                    dtype=ctx.dtype)
        if self.use_transformer:
            ctx = ctx + self.pos_emb.weight[: ctx.shape[1]].unsqueeze(0)
            ctx = self.ctx_enc(ctx, src_key_padding_mask=~ctx_mask)
            ctx = self.ctx_norm(ctx)
        weights = ctx_mask.to(ctx.dtype)
        summary = (ctx * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp(min=1.0)
        return ctx, summary

    def anchor_delta(self, ctx_ab, ctx_lowlevel, ctx_mask, cand_ab, cand_lowlevel):
        last = ctx_mask.long().sum(1).clamp(min=1) - 1
        rows = torch.arange(ctx_ab.shape[0], device=ctx_ab.device)
        anchor_ab = ctx_ab[rows, last]
        anchor_ll = ctx_lowlevel[rows, last]
        return torch.cat([cand_ab - anchor_ab.unsqueeze(1),
                          cand_lowlevel - anchor_ll.unsqueeze(1)], dim=-1)

    def score(self, summary, cand, ctx=None, ctx_mask=None, delta=None):
        if self.use_transformer and ctx is not None and ctx_mask is not None:
            attended, _ = self.cross(cand, ctx, ctx, key_padding_mask=~ctx_mask,
                                     need_weights=False)
            cand = self.cross_norm(cand + attended)
        ctx = summary.unsqueeze(1).expand_as(cand)
        parts = [cand, ctx, cand * ctx]
        if self.use_delta:
            parts.append(self.delta_net(delta))
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)

    def forward(self, ctx_ab, ctx_artist, ctx_year, ctx_genre, ctx_lowlevel, ctx_mask,
                cand_ab, cand_artist, cand_year, cand_genre, cand_lowlevel):
        ctx, summary = self.encode_context(ctx_ab, ctx_artist, ctx_year, ctx_genre,
                                           ctx_lowlevel, ctx_mask)
        cand = self.encode_tracks(cand_ab, cand_artist, cand_year, cand_genre, cand_lowlevel)
        delta = None
        if self.use_delta:
            delta = self.anchor_delta(ctx_ab, ctx_lowlevel, ctx_mask, cand_ab, cand_lowlevel)
        return self.score(summary, cand, ctx, ctx_mask, delta=delta)


def _year_features(years, mean: float, std: float) -> torch.Tensor:
    known = (years > 0).float()
    z = torch.where(years > 0, (years - mean) / std, torch.zeros_like(years))
    return torch.stack([z, known], dim=-1)


def _unpack_genre(bitmap: np.ndarray) -> torch.Tensor:
    """[..., 65] uint8 -> [..., 514] float: 512 bits little-endian + two flags."""
    bitmap = np.asarray(bitmap, dtype=np.uint8)
    bits = np.unpackbits(bitmap[..., :GENRE_BYTES], axis=-1, bitorder="little")
    flags = bitmap[..., GENRE_FLAG]
    has = ((flags & GENRE_FLAG_HAS) > 0).astype(np.float32)
    other = ((flags & GENRE_FLAG_OTHER) > 0).astype(np.float32)
    return torch.from_numpy(
        np.concatenate([bits.astype(np.float32), has[..., None], other[..., None]], -1))


class SpicaRanker:
    """Loaded checkpoint plus the preprocessing the training pipeline used."""

    def __init__(self, model: Ranker, config: dict, device: str = "cpu"):
        self.model = model.to(device).eval()
        self.config = config
        self.device = device
        self.artists = {name: i for i, name in enumerate(config["artists"])}
        self.lowlevel_mean = torch.tensor(config["lowlevel_mean"], dtype=torch.float32)
        self.lowlevel_std = torch.tensor(config["lowlevel_std"], dtype=torch.float32)
        self.year_mean = float(config["year_mean"])
        self.year_std = float(config["year_std"])
        self.n_ctx = int(config.get("n_ctx", N_CTX))
        self.lowlevel_dim = int(config["model"].get("lowlevel_dim", 442))

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str = "cpu") -> SpicaRanker:
        """Load from a local directory or a Hugging Face repo id."""
        path = Path(path)
        if not path.exists():
            from huggingface_hub import snapshot_download

            path = Path(snapshot_download(repo_id=str(path)))
        config = json.loads((path / "config.json").read_text())
        cfg = ModelConfig(**{f.name: config["model"][f.name]
                             for f in fields(ModelConfig) if f.name in config["model"]})
        model = Ranker(cfg, int(config["n_artists"]), int(config.get("n_ctx", N_CTX)))
        state = load_file(path / "model.safetensors")
        model.load_state_dict(state)
        return cls(model, config, device=device)

    # -- preprocessing -----------------------------------------------------
    def _track_tensor(self, track: dict) -> dict:
        ab = torch.tensor(track["ab"], dtype=torch.float32)
        low = torch.tensor(track["lowlevel"], dtype=torch.float32)
        low = torch.clamp((low - self.lowlevel_mean) / self.lowlevel_std, -10.0, 10.0)
        year = torch.tensor([float(track.get("year") or 0.0)], dtype=torch.float32)
        year = _year_features(year, self.year_mean, self.year_std)[0]
        artist = 0
        name = track.get("artist")
        if isinstance(name, int):
            artist = name
        elif isinstance(name, str):
            artist = self.artists.get(name, 0)
        bitmap = track.get("genre")
        if bitmap is None:
            genre = torch.zeros(GENRE_DIM, dtype=torch.float32)
        else:
            genre = _unpack_genre(np.array(list(bitmap), dtype=np.uint8))
        return {"ab": ab, "lowlevel": low, "year": year, "artist": artist, "genre": genre}

    def _context_tensor(self, context: list[dict]) -> dict:
        tracks = [self._track_tensor(t) for t in context][-self.n_ctx:]
        n = len(tracks)
        pad = self.n_ctx - n
        out = {
            "ab": torch.stack([t["ab"] for t in tracks] + [torch.zeros(AB_DIM)] * pad),
            "lowlevel": torch.stack([t["lowlevel"] for t in tracks]
                                    + [torch.zeros(self.lowlevel_dim)] * pad),
            "year": torch.stack([t["year"] for t in tracks] + [torch.zeros(2)] * pad),
            "genre": torch.stack([t["genre"] for t in tracks] + [torch.zeros(GENRE_DIM)] * pad),
            "artist": torch.tensor([t["artist"] for t in tracks] + [0] * pad,
                                   dtype=torch.long),
            "mask": torch.tensor([True] * n + [False] * pad),
        }
        return out

    # -- inference ---------------------------------------------------------
    @torch.no_grad()
    def score(self, context: list[dict], candidates: list[dict]) -> torch.Tensor:
        """Logits for each candidate; softmax gives the ranking distribution."""
        ctx = self._context_tensor(context)
        cand = [self._track_tensor(t) for t in candidates]
        dev = self.device
        ctx_ab, ctx_ll = ctx["ab"].unsqueeze(0).to(dev), ctx["lowlevel"].unsqueeze(0).to(dev)
        mask = ctx["mask"].unsqueeze(0).to(dev)
        ctx_enc, summary = self.model.encode_context(
            ctx_ab, ctx["artist"].unsqueeze(0).to(dev), ctx["year"].unsqueeze(0).to(dev),
            ctx["genre"].unsqueeze(0).to(dev), ctx_ll, mask,
        )
        ab = torch.stack([c["ab"] for c in cand]).unsqueeze(0).to(dev)
        ll = torch.stack([c["lowlevel"] for c in cand]).unsqueeze(0).to(dev)
        emb = self.model.encode_tracks(
            ab, torch.tensor([c["artist"] for c in cand]).unsqueeze(0).to(dev),
            torch.stack([c["year"] for c in cand]).unsqueeze(0).to(dev),
            torch.stack([c["genre"] for c in cand]).unsqueeze(0).to(dev), ll,
        )
        delta = None
        if self.model.use_delta:
            delta = self.model.anchor_delta(ctx_ab, ctx_ll, mask, ab, ll)
        return self.model.score(summary, emb, ctx_enc, mask, delta=delta).squeeze(0).cpu()
