"""Shared track encoder: low-level acoustic features, artist identity, year, genres."""

from __future__ import annotations

import torch
from torch import nn

from ..config import GENRE_DIM, ModelConfig


class TrackEncoder(nn.Module):
    """One track -> one d_model vector; the same weights for every position."""

    def __init__(self, cfg: ModelConfig, n_artists: int):
        super().__init__()
        self.use_artist = cfg.use_artist
        self.use_year = cfg.use_year
        self.use_genre = cfg.use_genre
        self.use_lowlevel = cfg.use_lowlevel

        self.artist_emb = nn.Embedding(n_artists, cfg.artist_dim, padding_idx=0)
        self.artist_net = nn.Sequential(nn.Linear(cfg.artist_dim, cfg.artist_dim), nn.GELU())
        # two inputs: standardised year, and whether the year is known
        self.year_net = nn.Sequential(nn.Linear(2, cfg.year_dim), nn.GELU())
        self.genre_net = nn.Sequential(
            nn.Linear(GENRE_DIM, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.LayerNorm(cfg.hidden),
        )

        self.lowlevel_net = nn.Sequential(
            nn.Linear(cfg.lowlevel_dim, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.LayerNorm(cfg.hidden),
        )
        self.use_vectors = cfg.use_vectors
        if cfg.use_vectors:
            self.vectors_dim = cfg.vector_dim
            self.vectors_net = nn.Sequential(
                nn.Linear(cfg.vector_dim, cfg.hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.LayerNorm(cfg.hidden),
            )

        in_dim = (
            +(cfg.hidden if cfg.use_lowlevel else 0)
            + (cfg.hidden if cfg.use_vectors else 0)
            + (cfg.artist_dim if cfg.use_artist else 0)
            + (cfg.year_dim if cfg.use_year else 0)
            + (cfg.hidden if cfg.use_genre else 0)
        )
        self.proj = nn.Sequential(
            nn.Linear(in_dim, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.out_dim = cfg.d_model

    def forward(
        self,
        artist: torch.Tensor,
        year: torch.Tensor,
        genre: torch.Tensor,
        lowlevel: torch.Tensor,
        vectors: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        if self.use_lowlevel:
            parts.append(self.lowlevel_net(lowlevel))
        if self.use_vectors:
            if vectors is None:
                raise ValueError(
                    "this encoder was trained with a vector block but no vectors were "
                    "passed: refusing to score with a zeroed block"
                )
            parts.append(self.vectors_net(vectors))
        if self.use_artist:
            parts.append(self.artist_net(self.artist_emb(artist)))
        if self.use_year:
            parts.append(self.year_net(year))
        if self.use_genre:
            parts.append(self.genre_net(genre))
        return self.proj(torch.cat(parts, dim=-1))
