"""Train the next-track ranker with in-batch negatives.

Each context in a batch is scored against every positive in that batch. A
candidate is masked out when it is the row's own positive, a duplicate column, a
recorded successor of the row's anchor (so a real answer is never called wrong),
or acoustically indistinguishable from the context / anchor.

Example::

    python -m train.ranker.train --name main --epochs 10 --ipw-beta 0.5 \\
        --sources kexp deezer
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from . import eval as evaluate
from .config import ModelConfig
from .data.dataset import PoolData, SplitData, load_meta
from .models.ranker import Ranker


def model_config(args) -> ModelConfig:
    return ModelConfig(
        d_model=args.d_model,
        hidden=args.hidden,
        artist_dim=args.artist_dim,
        dropout=args.dropout,
        use_artist=not args.no_artist,
        use_year=not args.no_year,
        use_genre=not args.no_genre,
        use_lowlevel=not args.no_lowlevel,
        use_transformer=getattr(args, "context_transformer", False),
        layers=getattr(args, "layers", 2),
        nhead=getattr(args, "nhead", 4),
        ff=getattr(args, "ff", 256),
        use_context=not (
            getattr(args, "null_context", False) or getattr(args, "no_context", False)
        ),
        use_delta=getattr(args, "anchor_delta", False),
        use_vectors=getattr(args, "use_vectors", False),
    )


def build_model(args, meta: dict) -> Ranker:
    cfg = model_config(args)
    ll_dim = len(meta["lowlevel"]["columns"])
    vec_dim = len((meta.get("vectors") or {}).get("columns") or [])
    cfg = replace(cfg, lowlevel_dim=ll_dim, delta_dim=ll_dim, vector_dim=vec_dim)
    return Ranker(cfg, meta["n_artists"], config.N_CTX)


def successor_index(data: SplitData) -> tuple[np.ndarray, int]:
    """Sorted ``track * n_pool + later_track`` keys, window = the context length.

    A set can run Z -> A -> C -> F, so C is a plausible continuation of a set
    ending in A even though it was not the immediate next track. Every row's
    context is the up-to-6 tracks preceding its positive, so each ``ctx[j] -> pos``
    pair records "pos followed ctx[j] within 6 steps".
    """
    ctx_len = np.asarray(data.ctx_len)
    ctx_pool = np.asarray(data.ctx_pool)
    pos = np.asarray(data.pos_pool).astype(np.int64)
    # Must exceed every positive id too: the max *context* id can be smaller.
    n_pool = int(max(ctx_pool.max(), pos.max())) + 2
    parts = []
    for j in range(config.N_CTX):
        keep = ctx_len > j
        parts.append(ctx_pool[keep, j].astype(np.int64) * n_pool + pos[keep])
    return np.unique(np.concatenate(parts)), n_pool


def mask_candidates(
    batch: dict,
    ids: torch.Tensor,
    anchor: torch.Tensor,
    device: str,
    index: tuple[np.ndarray, int] | None,
    min_cos: float,
    ctx_mask: torch.Tensor | None = None,
    keep_same_anchor: bool = True,
) -> torch.Tensor:
    """Boolean keep-mask for the [B, B] score matrix."""
    rows = ids.shape[0]
    idx = torch.arange(rows, device=device)
    eye = idx[None, :] == idx[:, None]  # the row's own positive: never masked
    eq = ids[:, None] == ids[None, :]
    first_column = ~(eq & (idx[None, :] < idx[:, None])).any(dim=0)
    # Same anchor: what followed this record once is a valid answer for the other.
    # With soft targets those columns carry target mass, so they must not be masked.
    same_anchor = (
        (anchor[:, None] == anchor[None, :]) if keep_same_anchor else torch.zeros_like(eye)
    )
    keep = eye | (~eq & ~same_anchor & first_column[None, :])

    if index is not None:
        keys, n_pool = index
        a = anchor.cpu().numpy().astype(np.int64)
        c = ids.cpu().numpy().astype(np.int64)
        q = a[:, None] * n_pool + c[None, :]
        j = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
        recorded = torch.from_numpy(keys[j] == q).to(device)
        keep = keep & ~(recorded & ~eye)

    if min_cos > 0:
        cand = batch["pos_lowlevel"].to(device)
        ctx = batch["ctx_lowlevel"].to(device)
        clen = batch["ctx_len"].to(device)
        if ctx_mask is not None:
            m = ctx_mask.to(ctx.dtype)
        else:
            m = (torch.arange(config.N_CTX, device=device)[None, :] < clen[:, None]).to(ctx.dtype)
        mean = (ctx * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        anchor_vec = ctx[torch.arange(rows, device=device), (clen - 1).clamp(min=0)]
        unit = torch.nn.functional.normalize
        c = unit(cand, dim=-1)
        too_close = (c @ unit(mean, dim=-1).T) > min_cos
        too_close |= (c @ unit(anchor_vec, dim=-1).T) > min_cos
        keep = keep & ~(too_close & ~eye)
    return keep


def forward_inbatch(
    model: Ranker,
    batch: dict,
    device: str,
    index: tuple[np.ndarray, int] | None = None,
    min_cos: float = 0.0,
    ctx_mask: torch.Tensor | None = None,
    neg: dict | None = None,
    soft: float = 0.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if ctx_mask is not None:
        mask = ctx_mask.to(device)
    else:
        mask = torch.arange(config.N_CTX, device=device)[None, :] < batch["ctx_len"][:, None].to(
            device
        )
    ctx_vec = batch["ctx_vectors"].to(device) if "ctx_vectors" in batch else None
    pos_vec = batch["pos_vectors"].to(device) if "pos_vectors" in batch else None
    ctx, summary = model.encode_context(
        batch["ctx_artist"].to(device),
        batch["ctx_year"].to(device),
        batch["ctx_genre"].to(device),
        batch["ctx_lowlevel"].to(device),
        mask,
        ctx_vectors=ctx_vec,
    )
    cand = model.encode_tracks(
        batch["pos_artist"].to(device),
        batch["pos_year"].to(device),
        batch["pos_genre"].to(device),
        batch["pos_lowlevel"].to(device),
        pos_vec,
    )
    rows = cand.shape[0]
    delta = None
    if model.use_delta:
        pos_ll = batch["pos_lowlevel"].to(device)
        delta = model.anchor_delta(
            batch["ctx_lowlevel"].to(device),
            mask,
            pos_ll.unsqueeze(0).expand(rows, rows, -1),
        )
    logits = model.score(summary, cand.unsqueeze(0).expand(rows, rows, -1), ctx, mask, delta=delta)
    # With soft targets the recorded successors are answers, not false negatives,
    # so they stay in the logits: the successor index only builds the target.
    keep = mask_candidates(
        batch,
        batch["pos_pool"].to(device),
        batch["anchor"].to(device),
        device,
        None if soft > 0 else index,
        min_cos,
        ctx_mask=mask,
        keep_same_anchor=soft <= 0,
    )
    logits = logits.masked_fill(~keep, float("-inf"))
    if neg is not None:
        k = neg["ids"].shape[1]
        extra = model.encode_tracks(
            neg["artist"].to(device).reshape(rows, k),
            neg["year"].to(device).reshape(rows, k, -1),
            neg["genre"].to(device).reshape(rows, k, -1),
            neg["lowlevel"].to(device).reshape(rows, k, -1),
        )
        extra_delta = None
        if model.use_delta:
            extra_delta = model.anchor_delta(
                batch["ctx_lowlevel"].to(device),
                mask,
                neg["lowlevel"].to(device).reshape(rows, k, -1),
            )
        extra_logits = model.score(summary, extra, ctx, mask, delta=extra_delta)
        logits = torch.cat(
            [logits, extra_logits.masked_fill(~neg["keep"].to(device), float("-inf"))], dim=1
        )
    if soft > 0:
        # Multi-positive target: the row's own positive plus every recorded
        # successor of its anchor present in the batch, each with weight ``soft``.
        idx = torch.arange(rows, device=device)
        q = torch.zeros((rows, rows), device=device)
        q[idx, idx] = 1.0
        if index is not None:
            keys, n_pool = index
            a = batch["anchor"].numpy().astype(np.int64)
            c = batch["pos_pool"].numpy().astype(np.int64)
            probe = a[:, None] * n_pool + c[None, :]
            j = np.clip(np.searchsorted(keys, probe), 0, len(keys) - 1)
            found = torch.from_numpy(keys[j] == probe).to(device)
            q = torch.where(found & (idx[None, :] != idx[:, None]), torch.full_like(q, soft), q)
        q = q * keep
        q = q / q.sum(1, keepdim=True).clamp(min=1e-9)
        if logits.shape[1] > rows:
            q = torch.cat([q, torch.zeros((rows, logits.shape[1] - rows), device=device)], dim=1)
        return logits, q
    return logits


class ArtistNeighbours:
    """Candidates that share the anchor's artist.

    The station never plays the same artist twice, and 59% of the model's top picks
    over the catalogue are exactly that, because in-batch negatives almost never
    contain one and the rule is therefore never learned. These are unambiguous
    negatives: same artist, not a recorded successor of the anchor.
    """

    def __init__(self, pool, n_negs: int, seed: int = 0):
        self.pool = pool
        self.k = n_negs
        self.rng = np.random.default_rng(seed)
        artist = np.asarray(pool.artist)
        self.order = np.argsort(artist, kind="stable")
        uniq, first, counts = np.unique(artist[self.order], return_index=True, return_counts=True)
        size = int(artist.max()) + 1
        self.first = np.full(size, -1, dtype=np.int64)
        self.count = np.zeros(size, dtype=np.int64)
        self.first[uniq] = first
        self.count[uniq] = counts

    def sample(self, artists: np.ndarray) -> np.ndarray:
        """[B] artist ids -> [B, k] pool ids of other tracks by that artist."""
        artists = np.where(artists > 0, artists, 0)  # 0 = OOV: no real peers
        first = self.first[artists]
        count = self.count[artists]
        ok = count > 0
        draw = self.rng.random((len(artists), self.k))
        idx = first[:, None] + np.minimum(
            (draw * count[:, None]).astype(np.int64), count[:, None] - 1
        )
        ids = self.order[np.maximum(idx, 0)]
        ids[~ok] = -1
        ids[artists == 0] = -1
        return ids.astype(np.int64)


class UniformNeighbours:
    """The control for ``ArtistNeighbours``: the same number of extra candidates,
    drawn uniformly instead of by artist.

    It separates "the extra hard negatives changed the optimisation" from "the
    artist rule poisoned the AB representation", which look identical in the result.
    """

    def __init__(self, pool, n_negs: int, seed: int = 0):
        self.size = len(pool)
        self.k = n_negs
        self.rng = np.random.default_rng(seed)

    def sample(self, artists: np.ndarray) -> np.ndarray:
        return self.rng.integers(0, self.size, (len(artists), self.k)).astype(np.int64)


def build_artist_negs(batch: dict, sampler, pool, index, device: str) -> dict:
    """Sample, encode and mask the per-row same-artist negatives."""
    clen = batch["ctx_len"].numpy()
    artist = batch["ctx_artist"].numpy()
    anchor_artist = artist[np.arange(len(clen)), np.maximum(clen - 1, 0)]
    ids = sampler.sample(anchor_artist)
    k = ids.shape[1]

    pos = batch["pos_pool"].numpy().astype(np.int64)
    ctx = batch["ctx_pool"].numpy().astype(np.int64)
    anchor = batch["anchor"].numpy().astype(np.int64)
    keep = ids >= 0
    keep &= ids != pos[:, None]
    keep &= ~(ids[:, :, None] == ctx[:, None, :]).any(-1)
    # one copy of each candidate: duplicates would each get probability mass
    first_seen = np.ones_like(keep, dtype=bool)
    for j in range(1, k):
        first_seen[:, j] = ~(ids[:, j : j + 1] == ids[:, :j]).any(-1)
    keep &= first_seen
    if index is not None:
        keys, n_pool = index
        q = anchor[:, None] * n_pool + np.maximum(ids, 0)
        j = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
        keep &= ~(keys[j] == q)

    feats = pool.batch(np.maximum(ids.reshape(-1), 0))
    return {
        "ids": torch.from_numpy(ids),
        "keep": torch.from_numpy(keep),
        "artist": feats["artist"],
        "year": feats["year"],
        "genre": feats["genre"],
        "lowlevel": feats["lowlevel"],
    }


def chop_mask(ctx_len: torch.Tensor, p: float, minimum: int, n_ctx: int):
    """Keep only the most recent L tracks for a random subset of rows.

    Training contexts average ~2 tracks while evaluation is mostly one, so the
    model is fitted on longer histories than it is scored on.
    """
    if p <= 0:
        return None
    rows = ctx_len.shape[0]
    pick = torch.rand(rows) < p
    if not pick.any():
        return None
    lo = torch.minimum(torch.full_like(ctx_len, minimum), ctx_len)
    span = (ctx_len - lo + 1).float()
    L = ctx_len.clone()
    L[pick] = (lo[pick].float() + torch.rand(int(pick.sum())) * span[pick]).long()
    L = torch.minimum(L.clamp(min=1), ctx_len)
    pos = torch.arange(n_ctx)[None, :]
    return (pos >= (ctx_len - L)[:, None]) & (pos < ctx_len[:, None])


def drop_artist(ids: torch.Tensor, p: float) -> torch.Tensor:
    return torch.where(torch.rand(ids.shape) < p, torch.zeros_like(ids), ids)


def batch_loss(logits: torch.Tensor, target: torch.Tensor | None = None) -> torch.Tensor:
    """Cross-entropy over the batch candidates: soft targets when given, else one-hot."""
    if target is not None:
        # -inf would make 0 * -inf NaN on masked columns; a large finite floor is
        # identical after softmax.
        safe = logits.masked_fill(~torch.isfinite(logits), -1e4)
        return -(target * torch.log_softmax(safe.float(), dim=1)).sum(1).mean()
    return torch.nn.functional.cross_entropy(
        logits.float(), torch.arange(logits.shape[0], device=logits.device)
    )


def evaluate_loss(model: Ranker, loader, index, min_cos: float, device: str,
                  soft: float = 0.0) -> float:
    """Mean held-out loss with the training objective.

    With soft successors this is the same multi-positive cross-entropy the model
    trains on (own positive plus the batch's recorded successors), so it is
    comparable with the training curve and moves with the pooled metric. Without
    it the target is one-hot, which counts recorded continuations as errors.
    """
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            out = forward_inbatch(model, batch, device, index, min_cos, soft=soft)
            if soft > 0:
                logits, target = out
                loss = batch_loss(logits, target)
            else:
                logits = out
                loss = batch_loss(logits)
            total += float(loss) * logits.shape[0]
            n += logits.shape[0]
    model.train()
    return total / max(n, 1)


def inverse_propensity(data: SplitData, beta: float) -> np.ndarray | None:
    """Weight rows by 1/plays**beta, capped so the sampler cannot collapse."""
    if not beta:
        return None
    pos = np.asarray(data.pos_pool)
    counts = np.bincount(pos[pos >= 0], minlength=int(pos.max()) + 1).astype(np.float64)
    plays = counts[np.maximum(pos, 0)]
    weights = (1.0 / np.maximum(plays, 1.0)) ** beta
    weights /= weights.mean()
    return weights


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=400)
    defaults = ModelConfig()
    ap.add_argument("--d-model", type=int, default=defaults.d_model)
    ap.add_argument("--hidden", type=int, default=defaults.hidden)
    ap.add_argument("--artist-dim", type=int, default=defaults.artist_dim)
    ap.add_argument("--dropout", type=float, default=defaults.dropout)
    ap.add_argument("--no-artist", action="store_true")
    ap.add_argument("--no-year", action="store_true")
    ap.add_argument("--no-genre", action="store_true")
    ap.add_argument("--no-lowlevel", action="store_true")
    ap.add_argument(
        "--use-vectors",
        action="store_true",
        help="add the AB vector block (THPCP/HPCP) as an encoder input",
    )
    ap.add_argument(
        "--context-transformer",
        action="store_true",
        help="add the context transformer and candidate cross-attention",
    )
    ap.add_argument("--layers", type=int, default=ModelConfig().layers)
    ap.add_argument("--nhead", type=int, default=ModelConfig().nhead)
    ap.add_argument("--ff", type=int, default=ModelConfig().ff)
    ap.add_argument(
        "--anchor-delta",
        action="store_true",
        help="feed candidate-minus-anchor deltas of the raw lowlevel "
        "features to the head: the transition itself, rather than "
        "only two absolute descriptions",
    )
    ap.add_argument(
        "--null-context",
        action="store_true",
        help="zero the pooled context: a context-free null test",
    )
    ap.add_argument("--sources", nargs="*", default=None, help="sources to train on (default: all)")
    ap.add_argument(
        "--eval-test",
        action="store_true",
        help="also score the held-out test split; off by default so model selection cannot see it",
    )
    ap.add_argument(
        "--artist-negs",
        type=int,
        default=0,
        help="add this many same-artist candidates per row to every step; "
        "the station never repeats an artist, and in-batch negatives "
        "almost never contain one",
    )
    ap.add_argument(
        "--random-negs",
        type=int,
        default=0,
        help="control for --artist-negs: the same number of extra "
        "candidates drawn uniformly, so the effect of the extra "
        "negatives can be told apart from the effect of the artist",
    )
    ap.add_argument(
        "--drop-artist-repeat",
        action="store_true",
        help="drop training rows whose positive repeats an artist from the "
        "context: production could not have offered them",
    )
    ap.add_argument(
        "--min-train-ctx",
        type=int,
        default=0,
        help="train only on rows with at least this many context tracks; "
        "evaluation always uses every row",
    )
    ap.add_argument(
        "--eval-sources",
        nargs="*",
        default=None,
        help="sources to evaluate on (default: all, whatever training used)",
    )
    ap.add_argument(
        "--ctx-chop",
        type=float,
        default=0.0,
        help="fraction of training rows whose context keeps only a random recent prefix",
    )
    ap.add_argument(
        "--ctx-min", type=int, default=1, help="shortest context a chopped row may keep"
    )
    ap.add_argument("--ipw-beta", type=float, default=0.0)
    ap.add_argument("--artist-dropout", type=float, default=0.0)
    ap.add_argument("--artist-remap", action="store_true")
    ap.add_argument(
        "--min-neg-cos",
        type=float,
        default=0.95,
        help="drop candidates this close to the context or anchor. "
        "Calibrated per feature space: 0.90 on the old 71-dim highlevel "
        "vectors masked 0.04%% of random pairs; on standardised lowlevel "
        "0.90 masks 0.34%%, and 0.95 restores the same selectivity",
    )
    ap.add_argument(
        "--soft-successors",
        type=float,
        default=0.0,
        help="spread target mass over the anchor's recorded successors: "
        "weight of each non-positive successor (0 = one-hot)",
    )
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument(
        "--select",
        choices=["loss", "r@1", "ndcg@10"],
        default="r@1",
        help="checkpoint criterion on the val split; higher is better "
        "for the metric choices, lower for loss",
    )
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument(
        "--eval-rows", type=int, default=20000, help="rows used for per-epoch model selection"
    )
    ap.add_argument(
        "--pooled-k", type=int, default=256, help="pooled candidates for the final report"
    )
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    run = config.run_dir(args.name)
    (run / "args.json").write_text(json.dumps(vars(args), indent=1))
    meta = load_meta()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = build_model(args, meta).to(args.device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    train_ds = SplitData("train", artist_remap=args.artist_remap)
    index = successor_index(train_ds)
    print(f"successor index (window <= {config.N_CTX}): {len(index[0]):,} pairs", flush=True)

    sampler, indices = None, None
    if args.min_train_ctx > 1:
        keep = np.flatnonzero(np.asarray(train_ds.ctx_len) >= args.min_train_ctx)
        indices = keep if indices is None else np.intersect1d(indices, keep)
        print(f"training on ctx_len >= {args.min_train_ctx}: {len(indices):,} rows", flush=True)
    if args.drop_artist_repeat:
        ca = np.asarray(train_ds.ctx_artist)
        cl = np.asarray(train_ds.ctx_len)
        pa = np.asarray(train_ds.pos_artist)
        # id 0 is OOV: two different unseen artists are not a repeat.
        repeat = (
            (ca == pa[:, None])
            & (pa[:, None] > 0)
            & (np.arange(config.N_CTX)[None, :] < cl[:, None])
        ).any(1)
        keep = np.flatnonzero(~repeat)
        indices = keep if indices is None else np.intersect1d(indices, keep)
        print(
            f"dropping artist repeats: {repeat.mean():.1%} of rows, {len(indices):,} left",
            flush=True,
        )
    if args.sources:
        names = meta["pool"]["sources"]
        codes = [names.index(n) for n in args.sources]
        keep = np.flatnonzero(np.isin(np.asarray(train_ds.source), codes))
        indices = keep if indices is None else np.intersect1d(indices, keep)
        print(f"training on {args.sources}: {len(indices):,} rows", flush=True)
    weights = inverse_propensity(train_ds, args.ipw_beta)
    subset = indices if indices is not None else np.arange(len(train_ds))
    if weights is not None:
        w = weights[subset]
        sampler = torch.utils.data.WeightedRandomSampler(
            torch.as_tensor(w, dtype=torch.double), num_samples=len(w), replacement=True
        )
        ess = float(w.sum() ** 2 / (w**2).sum())
        print(f"IPW beta={args.ipw_beta}: ESS {ess:.0f} rows ({ess / len(w):.1%})", flush=True)
        loader_ds = torch.utils.data.Subset(train_ds, subset)
        loader_shuffle = False
    else:
        loader_ds = torch.utils.data.Subset(train_ds, subset) if indices is not None else train_ds
        loader_shuffle = True

    val_ds = SplitData("val", artist_remap=args.artist_remap)
    val_rows = evaluate.source_rows(val_ds, args.eval_sources)
    val_subset = torch.utils.data.Subset(val_ds, val_rows) if val_rows is not None else val_ds
    val_loader = DataLoader(
        val_subset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
    )
    train_loader = DataLoader(
        loader_ds,
        batch_size=args.batch_size,
        shuffle=loader_shuffle,
        sampler=sampler,
        num_workers=args.workers,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    neg_sampler, neg_pool = None, None
    if args.artist_negs > 0:
        neg_pool = PoolData()
        neg_sampler = ArtistNeighbours(neg_pool, args.artist_negs)
        print(f"artist negatives: {args.artist_negs} per row", flush=True)
    elif args.random_negs > 0:
        neg_pool = PoolData()
        neg_sampler = UniformNeighbours(neg_pool, args.random_negs)
        print(f"random negatives: {args.random_negs} per row (control)", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total = len(train_loader) * args.epochs
    warmup = min(args.warmup, total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(
            (s + 1) / warmup,
            0.5 * (1 + np.cos(np.pi * min(max(s - warmup, 0) / max(total - warmup, 1), 1.0))),
        ),
    )

    log = (run / "log.jsonl").open("a")
    best, stale, step = None, 0, 0
    for epoch in range(args.epochs):
        model.train()
        started, running = time.time(), 0.0
        for i, batch in enumerate(train_loader):
            if args.artist_dropout > 0:
                batch["ctx_artist"] = drop_artist(batch["ctx_artist"], args.artist_dropout)
                batch["pos_artist"] = drop_artist(batch["pos_artist"], args.artist_dropout)
            cmask = chop_mask(batch["ctx_len"], args.ctx_chop, args.ctx_min, config.N_CTX)
            neg = (
                build_artist_negs(batch, neg_sampler, neg_pool, index, args.device)
                if neg_sampler is not None
                else None
            )
            logits = forward_inbatch(
                model,
                batch,
                args.device,
                index,
                args.min_neg_cos,
                ctx_mask=cmask,
                neg=neg,
                soft=args.soft_successors,
            )
            if args.soft_successors > 0:
                logits, target = logits
                loss = batch_loss(logits, target)
            else:
                loss = batch_loss(logits)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            running += float(loss.detach())
            if (i + 1) % 50 == 0:
                print(f"  step {i + 1}/{len(train_loader)} loss {running / 50:.4f}", flush=True)
                running = 0.0
            if args.max_batches and i + 1 >= args.max_batches:
                break
        secs = time.time() - started

        if "batch" in locals():
            del batch
        loss_val = evaluate_loss(model, val_loader, index, args.min_neg_cos,
                                 args.device, soft=args.soft_successors)
        val = evaluate.pooled_evaluate(
            model,
            "val",
            keys=args.pooled_k,
            device=args.device,
            name=args.name,
            limit=args.eval_rows,
            sources=args.eval_sources,
        )
        print(
            f"epoch {epoch + 1}: {secs:.1f}s val loss {loss_val:.4f} "
            f"r@1 {val['overall']['r@1']:.4f} ndcg@10 {val['overall']['ndcg@10']:.4f}",
            flush=True,
        )
        log.write(
            json.dumps({"epoch": epoch + 1, "step": step, "val_loss": loss_val, "val": val}) + "\n"
        )
        log.flush()
        # Select on the metric the model is judged by. The val loss uses the
        # training objective (soft targets when enabled), so it is comparable with
        # the training curve, but it is still an in-batch surrogate; the pooled
        # metric is the deployed question.
        score = loss_val if args.select == "loss" else val["overall"][args.select]
        better = best is None or (score < best if args.select == "loss" else score > best)
        if better:
            best, stale = score, 0
            torch.save(
                {"model": model.state_dict(), "args": vars(args), "meta": meta}, run / "best.pt"
            )
            print("  saved best", flush=True)
        else:
            stale += 1
            if stale >= args.patience:
                print("early stop", flush=True)
                break

    ckpt = torch.load(run / "best.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    results = []
    # test is held out: evaluated once, deliberately, with --eval-test
    for split in ("val", "test") if args.eval_test else ("val",):
        results.append(
            evaluate.pooled_evaluate(
                model,
                split,
                keys=args.pooled_k,
                device=args.device,
                name=args.name,
                sources=args.eval_sources,
            )
        )
        r = results[-1]["overall"]
        print(f"{split}: r@1 {r['r@1']:.4f} ndcg@10 {r['ndcg@10']:.4f}", flush=True)
    (run / "results.json").write_text(json.dumps(results, indent=1))
    print(f"best val {args.select}: {best:.4f} -> {run}", flush=True)


if __name__ == "__main__":
    main()
