"""Rank the whole catalogue, not a 256-candidate sample.

The pooled evaluation answers "can the model order a shortlist of equally plausible
next tracks". That is not the deployed question any more: Spica hands the model a
library, and a library is 100k tracks, not 256. The two can disagree — a model can
order 256 draws well and still never surface the positive among 200k.

Two numbers matter here and they are different:

``hit@k``      can the model *find* the positive at all — the retriever question.
``r@1 at K``   if the library only had K tracks, how often is the positive first.
               Measured once per row as a full-catalogue rank ``rank`` and then
               derived: in a library of K the positive wins unless one of the
               ``rank-1`` tracks above it is drawn among the ``K-1`` decoys, so

                   P = (pool-rank) * (pool-rank-1) * ... / (pool-1) * (pool-2) * ...

The inference path this exercises is exactly the one Spica would use when it stops
preselecting: encode the catalogue once, then score every track against the context.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import config
from .data.dataset import PoolData, SplitData
from .export import load_model

R1_SIZES = (32, 256, 1024, 4096, 16384, 65536)


def r1_at(k: int, rank: int, pool: int) -> float:
    """R@1 for a library of ``k`` tracks, given the positive's full-pool rank.

    Computed as a product over the drawn slots rather than as a difference of
    log-gammas: at k in the tens of thousands the two logs are ~1e6 and cancel.
    """
    better = rank - 1
    if better <= 0:
        return 1.0
    if k - 1 > pool - rank:
        return 0.0
    j = np.arange(k - 1, dtype=np.float64)
    return float(np.exp(np.log1p(-better / (pool - 1 - j)).sum()))


def library_metrics(ranks: np.ndarray, pool: int) -> dict:
    """Retriever scores at catalogue scale."""
    out = {
        "n": len(ranks),
        "pool": int(pool),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(ranks.mean()),
        "p_better": float(((pool - ranks) / (pool - 1)).mean()),
        "r@1_measured": float((ranks == 1).mean()),
        "r@1_at": {str(k): float(np.mean([r1_at(k, r, pool) for r in ranks]))
                   for k in R1_SIZES},
    }
    for k in (10, 100, 1000, 10000):
        out[f"hit@{k}"] = float((ranks <= k).mean())
    return out


def _mbid_codes(ids: list[str]) -> np.ndarray:
    """One integer per distinct MBID.

    The catalogue is keyed per ``<source>:<mbid>``, so the same recording appears
    once per source. Those rows are the same track and must not count as tracks
    that beat the positive.
    """
    _, codes = np.unique([i.split(":", 1)[1] for i in ids], return_inverse=True)
    return codes.astype(np.int32)


def encode_catalogue(model, pool: PoolData, device: str, cache: Path) -> torch.Tensor:
    """The whole catalogue as one [tracks, d_model] matrix, cached per run.

    Encoding 200k tracks takes minutes; every experiment below wants the same
    matrix, and it only changes when the checkpoint or the prepared data does.
    """
    info = cache.with_suffix(".json")
    d = model.d_model
    if cache.exists() and info.exists():
        meta = json.loads(info.read_text())
        if meta.get("rows") == len(pool) and meta.get("d_model") == d:
            return torch.from_numpy(np.load(cache)).to(device)
    emb = torch.zeros(len(pool), d, device=device)
    for start in range(0, len(pool), 4096):
        stop = min(start + 4096, len(pool))
        b = pool.batch(np.arange(start, stop))
        with torch.no_grad():
            emb[start:stop] = model.encode_tracks(
                b["artist"].to(device), b["year"].to(device),
                b["genre"].to(device), b["lowlevel"].to(device),
                b.get("vectors").to(device) if "vectors" in b else None)
    np.save(cache, emb.cpu().numpy())
    info.write_text(json.dumps({"rows": len(pool), "d_model": d}))
    return emb


def full_ranks(model, data: SplitData, rows: np.ndarray, emb: torch.Tensor,
               mbid: np.ndarray, device: str, batch: int = 8,
               chunk: int = 20_000, verbose: bool = True) -> np.ndarray:
    """1-based rank of each row's positive among every catalogue track."""
    pos_pool = np.asarray(data.pos_pool)
    pos_mbid = mbid[pos_pool[rows]]
    n_pool = emb.shape[0]
    out = np.zeros(len(rows), dtype=np.int64)

    for start in range(0, len(rows), batch):
        sel = rows[start:start + batch]
        items = [data[i] for i in sel]
        b = len(sel)
        mask = (torch.arange(config.N_CTX, device=device)[None, :]
                < torch.stack([x["ctx_len"] for x in items]).to(device)[:, None])
        with torch.no_grad():
            ctx_vec = (torch.stack([x["ctx_vectors"] for x in items]).to(device)
                       if "ctx_vectors" in items[0] else None)
            ctx, summary = model.encode_context(
                torch.stack([x["ctx_artist"] for x in items]).to(device),
                torch.stack([x["ctx_year"] for x in items]).to(device),
                torch.stack([x["ctx_genre"] for x in items]).to(device),
                torch.stack([x["ctx_lowlevel"] for x in items]).to(device), mask,
                ctx_vectors=ctx_vec)

            def score(cand, _s=summary, _c=ctx, _m=mask):
                return model.score(_s, cand, _c, _m).float()

            own = torch.from_numpy(pos_pool[sel].astype(np.int64)).to(device)
            own_logit = score(emb[own].unsqueeze(1)).squeeze(1)
            # Context tracks are already on air; they are not alternatives.
            ahead = (score(ctx) > own_logit[:, None]).sum(1)
            want = torch.from_numpy(pos_mbid[start:start + b]).to(device)
            for lo in range(0, n_pool, chunk):
                hi = min(lo + chunk, n_pool)
                lg = score(emb[lo:hi].unsqueeze(0).expand(b, -1, -1))
                same = torch.from_numpy(mbid[lo:hi]).to(device)[None, :] == want[:, None]
                ahead = ahead + ((lg > own_logit[:, None]) & ~same).sum(1)
        out[start:start + b] = ahead.cpu().numpy() + 1
        if verbose:
            print(f"  {start + b}/{len(rows)}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="checkpoint directory under SPICA_RUNS")
    ap.add_argument("--checkpoint", default=None, help="explicit best.pt path")
    ap.add_argument("--split", default="val", choices=config.SPLITS)
    ap.add_argument("--rows", type=int, default=2000,
                    help="rows to rank; the whole catalogue is scored per row")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-cache", action="store_true",
                    help="re-encode the catalogue instead of reusing the run's copy")
    args = ap.parse_args()

    if args.checkpoint:
        ckpt = Path(args.checkpoint)
        run = ckpt.parent
    else:
        run = config.RUNS / (args.run or "latest")
        ckpt = run / "best.pt"
    model = load_model(ckpt, device=args.device).to(args.device)

    pool = PoolData()
    cache = run / "catalogue.f32.npy"
    if args.no_cache and cache.exists():
        cache.unlink()
    emb = encode_catalogue(model, pool, args.device, cache)

    data = SplitData(args.split)
    ids = json.loads((config.PREP / "pool" / "ids.json").read_text())
    mbid = _mbid_codes(ids)
    rows = np.sort(np.random.default_rng(args.seed).permutation(len(data))[:args.rows])

    ranks = full_ranks(model, data, rows, emb, mbid, args.device)
    per_source = {}
    src = np.asarray(data.source)[rows]
    for code, name in enumerate(data.meta["pool"]["sources"]):
        keep = src == code
        if keep.sum() >= 30:
            per_source[name] = library_metrics(ranks[keep], emb.shape[0])

    result = library_metrics(ranks, emb.shape[0])
    result["sources"] = per_source
    result["run"] = run.name
    result["split"] = args.split
    (run / "library.json").write_text(json.dumps(result, indent=1))

    print(f"\ncatalogue {emb.shape[0]:,} tracks   split {args.split}   "
          f"{len(ranks):,} rows\n")
    print(f"{'library K':>12s} {'R@1':>9s}")
    for k, v in result["r@1_at"].items():
        print(f"{int(k):12,d} {v:9.4f}")
    print(f"{emb.shape[0]:12,d} {result['r@1_measured']:9.4f}   (whole catalogue)")
    print(f"\nmedian rank {result['median_rank']:,.0f}   "
          f"p_better {result['p_better']:.3f}   "
          f"hit@1k {result['hit@1000']:.3f}")
    for name, m in per_source.items():
        print(f"  {name:7s} n {m['n']:5d}  median rank {m['median_rank']:9,.0f}  "
              f"hit@1k {m['hit@1000']:.3f}")
    print(f"\nwrote {run / 'library.json'}")


if __name__ == "__main__":
    main()
