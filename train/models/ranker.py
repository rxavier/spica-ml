"""Context ranker: a shared track encoder, a pooled context, and a score head.

The context is summarised by a masked mean over the recent tracks and compared
with each candidate through an explicit element-wise product. A 2-layer context
transformer with candidate cross-attention was tried and removed: on the pooled
evaluation it was worth ~10% of R@1 (.0366 with, .0328 without) for a third of
the parameters, dynamic masks in the artifact, and no other benefit.

The model therefore ranks by learned similarity to what has been playing, and
cannot distinguish order within the context — the same three tracks in a different
order give the same score.
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import ModelConfig
from .encoder import TrackEncoder


class Ranker(nn.Module):
    def __init__(self, cfg: ModelConfig, n_artists: int, n_ctx: int = 6):
        super().__init__()
        self.encoder = TrackEncoder(cfg, n_artists)
        d = self.encoder.out_dim
        self.d_model = d
        self.use_context = cfg.use_context
        self.use_transformer = cfg.use_transformer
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
        self.use_delta = cfg.use_delta
        if cfg.use_delta:
            self.delta_net = nn.Sequential(
                nn.Linear(cfg.delta_dim, d), nn.GELU(), nn.LayerNorm(d)
            )
        self.head = nn.Sequential(
            nn.Linear((4 if cfg.use_delta else 3) * d, d), nn.GELU(),
            nn.Dropout(cfg.dropout), nn.Linear(d, 1)
        )

    def encode_tracks(
        self,
        ab: torch.Tensor,
        artist: torch.Tensor,
        year: torch.Tensor,
        genre: torch.Tensor,
        lowlevel: torch.Tensor,
    ) -> torch.Tensor:
        shape = list(ab.shape[:-1])
        flat = self.encoder(
            ab.reshape(-1, ab.shape[-1]),
            artist.reshape(-1),
            year.reshape(-1, year.shape[-1]),
            genre.reshape(-1, genre.shape[-1]),
            lowlevel.reshape(-1, lowlevel.shape[-1]),
        )
        return flat.reshape(shape + [self.d_model])

    def encode_context(
        self,
        ctx_ab: torch.Tensor,
        ctx_artist: torch.Tensor,
        ctx_year: torch.Tensor,
        ctx_genre: torch.Tensor,
        ctx_lowlevel: torch.Tensor,
        ctx_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Context tokens and their pooled summary.

        ``use_context=False`` zeroes it, which makes the score independent of the
        context — the null test that proves a metric is not measuring a prior.
        """
        ctx = self.encode_tracks(ctx_ab, ctx_artist, ctx_year, ctx_genre, ctx_lowlevel)
        if not self.use_context:
            zeros = torch.zeros(ctx.shape[0], ctx.shape[2], device=ctx.device, dtype=ctx.dtype)
            return ctx, zeros
        if self.use_transformer:
            ctx = ctx + self.pos_emb.weight[: ctx.shape[1]].unsqueeze(0)
            ctx = self.ctx_enc(ctx, src_key_padding_mask=~ctx_mask)
            ctx = self.ctx_norm(ctx)
        weights = ctx_mask.to(ctx.dtype)
        summary = (ctx * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True
                                                                        ).clamp(min=1.0)
        return ctx, summary

    def anchor_delta(self, ctx_ab: torch.Tensor, ctx_lowlevel: torch.Tensor,
                     ctx_mask: torch.Tensor, cand_ab: torch.Tensor,
                     cand_lowlevel: torch.Tensor) -> torch.Tensor:
        """Candidate minus the most recent context track, per raw feature.

        The encoder stays context-free so the catalogue can be precomputed; this is
        the only place where two tracks are subtracted rather than compared as
        encoded embeddings.
        """
        last = ctx_mask.long().sum(1).clamp(min=1) - 1
        rows = torch.arange(ctx_ab.shape[0], device=ctx_ab.device)
        anchor_ab = ctx_ab[rows, last]
        anchor_ll = ctx_lowlevel[rows, last]
        return torch.cat([cand_ab - anchor_ab.unsqueeze(1),
                          cand_lowlevel - anchor_ll.unsqueeze(1)], dim=-1)

    def score(
        self,
        summary: torch.Tensor,
        cand: torch.Tensor,
        ctx: torch.Tensor | None = None,
        ctx_mask: torch.Tensor | None = None,
        delta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Logits of shape [batch, candidates] for precomputed candidate embeddings."""
        if self.use_transformer and ctx is not None and ctx_mask is not None:
            attended, _ = self.cross(cand, ctx, ctx, key_padding_mask=~ctx_mask,
                                     need_weights=False)
            cand = self.cross_norm(cand + attended)
        ctx = summary.unsqueeze(1).expand_as(cand)
        parts = [cand, ctx, cand * ctx]
        if self.use_delta:
            if delta is None:
                raise ValueError("score() needs delta for a --anchor-delta model")
            parts.append(self.delta_net(delta))
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)

    def forward(
        self,
        ctx_ab: torch.Tensor,
        ctx_artist: torch.Tensor,
        ctx_year: torch.Tensor,
        ctx_genre: torch.Tensor,
        ctx_lowlevel: torch.Tensor,
        ctx_mask: torch.Tensor,
        cand_ab: torch.Tensor,
        cand_artist: torch.Tensor,
        cand_year: torch.Tensor,
        cand_genre: torch.Tensor,
        cand_lowlevel: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits of shape [batch, candidates] with the positive first."""
        ctx, summary = self.encode_context(ctx_ab, ctx_artist, ctx_year, ctx_genre,
                                           ctx_lowlevel, ctx_mask)
        cand = self.encode_tracks(cand_ab, cand_artist, cand_year, cand_genre, cand_lowlevel)
        delta: torch.Tensor | None = None
        if self.use_delta:
            delta = self.anchor_delta(ctx_ab, ctx_lowlevel, ctx_mask, cand_ab, cand_lowlevel)
        return self.score(summary, cand, ctx, ctx_mask, delta=delta)
