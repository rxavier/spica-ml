"""Score against every observed successor, not the one that happened.

Exact-match R@1 calls the other observed continuations a miss, but a station only
needs *a* good next track: for a repeated anchor the corpus usually records several.
This measures whether the model surfaces any of them, which is the question the
deployed product asks.

``hit@K`` here means "the best-ranked observed successor is within the top K", over
the whole catalogue. Random is ``1 - (1 - |S|/N)^K`` for N allowed candidates.

Two ways to build the successor sets matter:

``--succ-from train`` (default)  what the corpus knows. The model trained on those
                                 sequences, so part of the score is memory of the
                                 association rather than generalisation.
``--holdout``                    builds the sets from val instead — sequences the
                                 model never saw — and drops the evaluated row's own
                                 positive, so the answer has to be a continuation
                                 observed somewhere else.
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
from .rank_library import encode_catalogue

KS = (1, 10, 32, 100)


def successor_sets(prep: Path, split: str) -> tuple[np.ndarray, list[np.ndarray]]:
    """anchor -> the distinct tracks recorded to follow it anywhere in ``split``.

    Every context position counts: a set running Z -> A -> C -> F means C continued
    A, even though A's immediate next track in that row was something else.
    """
    ctx = np.asarray(np.load(prep / "splits" / split / "ctx_pool.i32.npy", mmap_mode="r"))
    clen = np.asarray(np.load(prep / "splits" / split / "ctx_len.u8.npy", mmap_mode="r"))
    pos = np.asarray(np.load(prep / "splits" / split / "pos_pool.i32.npy", mmap_mode="r"))
    anchors, nxt = [], []
    for j in range(ctx.shape[1]):
        keep = clen > j
        anchors.append(ctx[keep, j].astype(np.int64))
        nxt.append(pos[keep].astype(np.int64))
    a = np.concatenate(anchors)
    b = np.concatenate(nxt)
    order = np.lexsort((b, a))
    a, b = a[order], b[order]
    bounds = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, len(a)]
    uniq = a[bounds[:-1]]
    sets = [np.unique(b[bounds[i]:bounds[i + 1]]) for i in range(len(uniq))]
    return uniq, sets


def cosine_spaces(prep: Path, meta: dict) -> dict:
    ab = np.asarray(np.load(prep / "pool" / "ab.f32.npy", mmap_mode="r"), dtype=np.float32)
    ll = np.asarray(np.load(prep / "pool" / "lowlevel.f32.npy", mmap_mode="r"),
                    dtype=np.float32)
    ll = np.clip((ll - np.asarray(meta["lowlevel_mean"], np.float32))
                 / np.asarray(meta["lowlevel_std"], np.float32), -10, 10)

    def unit(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-6)

    hl = unit((ab - ab.mean(0)) / ab.std(0).clip(min=1e-6))
    return {"cos AB-71": hl, "cos both": unit(np.concatenate([hl, unit(ll)], 1))}


def evaluate(model, data: SplitData, rows: np.ndarray, pool_artist: np.ndarray,
             emb: torch.Tensor, spaces: dict, succ_of, device: str,
             batch: int = 8, chunk: int = 20_000, verbose: bool = True) -> dict:
    """Rank the whole catalogue and locate each row's best observed successor."""
    space_t = {k: torch.from_numpy(v).to(device) for k, v in spaces.items()}
    ctx_artist = np.asarray(data.ctx_artist)
    ctx_len = np.asarray(data.ctx_len)
    ctx_pool = np.asarray(data.ctx_pool)
    ids = json.loads((config.PREP / "pool" / "ids.json").read_text())
    mbid_of = np.array([i.split(":", 1)[1] if ":" in i else i for i in ids])
    codes = {m: k for k, m in enumerate(sorted(set(mbid_of)))}
    pool_code = np.array([codes[m] for m in mbid_of], dtype=np.int64)
    anchor = ctx_pool[rows, np.maximum(ctx_len[rows] - 1, 0)]
    anchor_vec = {k: torch.from_numpy(v[anchor]).to(device) for k, v in spaces.items()}
    n_pool = emb.shape[0]
    names = ["model"] + list(spaces)

    rank = {n: np.full(len(rows), -1, dtype=np.int64) for n in names}
    set_size = np.zeros(len(rows), dtype=np.int64)
    allowed = np.zeros(len(rows), dtype=np.int64)

    for start in range(0, len(rows), batch):
        sel = rows[start:start + batch]
        items = [data[i] for i in sel]
        b = len(sel)
        mask = (torch.arange(config.N_CTX, device=device)[None, :]
                < torch.stack([x["ctx_len"] for x in items]).to(device)[:, None])
        sets = [succ_of(i) for i in sel]
        set_size[start:start + b] = [len(s) for s in sets]
        with torch.no_grad():
            ctx_vec = (torch.stack([x["ctx_vectors"] for x in items]).to(device)
                       if "ctx_vectors" in items[0] else None)
            ctx_t, summary = model.encode_context(
                torch.stack([x["ctx_artist"] for x in items]).to(device),
                torch.stack([x["ctx_year"] for x in items]).to(device),
                torch.stack([x["ctx_genre"] for x in items]).to(device),
                torch.stack([x["ctx_lowlevel"] for x in items]).to(device), mask,
                ctx_vectors=ctx_vec)

            def score(cand, _s=summary, _c=ctx_t, _m=mask):
                return model.score(_s, cand, _c, _m).float()

            # the best score among each row's own observed successors; the batch
            # dimension of the context cannot be shared with a single row's set
            best = {n: np.full(b, -np.inf) for n in names}
            for i, s in enumerate(sets):
                if len(s) == 0:
                    continue
                st = torch.from_numpy(s.astype(np.int64)).to(device)
                one = model.score(summary[i:i + 1], emb[st].unsqueeze(0),
                                  ctx_t[i:i + 1], mask[i:i + 1]).float()
                best["model"][i] = one.max().item()
                for name, space in space_t.items():
                    best[name][i] = (anchor_vec[name][start + i]
                                     * space[st]).sum(1).max().item()

            heard = torch.from_numpy(ctx_artist[sel].astype(np.int64)).to(device)
            heard = torch.where(mask, heard, torch.full_like(heard, -1))
            # The catalogue is keyed per source: the same recording under another
            # source is the same answer, not a competitor.
            heard_mbid = np.full((b, config.N_CTX), -1, dtype=np.int64)
            for j in range(config.N_CTX):
                live = np.asarray(ctx_len[sel]) > j
                ids_j = np.asarray(ctx_pool[sel, j])
                heard_mbid[live, j] = pool_code[np.maximum(ids_j[live], 0)]
            own_mbid = pool_code[np.asarray(data.pos_pool)[sel]]
            better = {n: torch.zeros(b, device=device) for n in names}
            for lo in range(0, n_pool, chunk):
                hi = min(lo + chunk, n_pool)
                p_artist = torch.from_numpy(pool_artist[lo:hi].astype(np.int64)).to(device)
                blocked = torch.zeros((b, hi - lo), dtype=torch.bool, device=device)
                p_code = torch.from_numpy(pool_code[lo:hi]).to(device)
                blocked |= p_code[None, :] == torch.from_numpy(own_mbid).to(device)[:, None]
                hm = torch.from_numpy(heard_mbid).to(device)
                for slot in range(heard.shape[1]):
                    blocked |= p_artist[None, :] == heard[:, slot][:, None]
                    blocked |= p_code[None, :] == hm[:, slot][:, None]
                allowed[start:start + b] += (~blocked).sum(1).cpu().numpy()

                lg = score(emb[lo:hi].unsqueeze(0).expand(b, -1, -1))
                bm = torch.from_numpy(best["model"]).to(device)
                # rank = number of candidates strictly above the best successor,
                # so rank 0 (hit@1) is reachable; ties favour the model.
                better["model"] += ((lg > bm[:, None]) & ~blocked).sum(1)
                del lg
                for name, space in space_t.items():
                    cs = anchor_vec[name][start:start + b] @ space[lo:hi].T
                    bc = torch.from_numpy(best[name]).to(device)
                    better[name] += ((cs > bc[:, None]) & ~blocked).sum(1)
        for name in names:
            rank[name][start:start + b] = better[name].cpu().numpy()
        if verbose:
            print(f"  {start + b}/{len(rows)}", flush=True)

    keep = set_size > 0
    out = {
        "n": int(keep.sum()),
        "set_median": float(np.median(set_size[keep])),
        "set_mean": float(set_size[keep].mean()),
        "allowed": float(allowed[keep].mean()),
        "scores": {},
    }
    for name in names:
        r = rank[name][keep]
        out["scores"][name] = {f"hit@{k}": float(np.mean(r < k)) for k in KS}
    out["_rank_model"] = rank["model"]
    p = set_size[keep] / allowed[keep]
    out["scores"]["random"] = {f"hit@{k}": float(1 - np.mean((1 - p) ** k)) for k in KS}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run name under SPICA_RUNS")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--split", default="val", choices=config.SPLITS)
    ap.add_argument("--succ-from", default="train", choices=config.SPLITS,
                    help="split the successor sets are read from (default train)")
    ap.add_argument("--holdout", action="store_true",
                    help="read successors from the evaluated split and drop the row's "
                         "own positive: a continuation the model never saw")
    ap.add_argument("--exclude-own", action="store_true",
                    help="drop the evaluated row's own positive from its set")
    ap.add_argument("--rows", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dump", action="store_true",
                    help="save per-row ranks so two runs can be compared paired")
    args = ap.parse_args()

    run = Path(args.checkpoint).parent if args.checkpoint else config.RUNS / (args.run or "latest")
    ckpt = Path(args.checkpoint) if args.checkpoint else run / "best.pt"
    model = load_model(ckpt, device=args.device).to(args.device)

    data = SplitData(args.split)
    meta = data.meta
    emb = encode_catalogue(model, PoolData(), args.device, run / "catalogue.f32.npy")
    pool_artist = np.asarray(np.load(config.PREP / "pool" / "artist.i32.npy", mmap_mode="r"))
    spaces = cosine_spaces(config.PREP, meta)

    source = args.split if args.holdout else args.succ_from
    uniq, sets = successor_sets(Path(config.PREP), source)
    ctx = np.asarray(data.ctx_pool)
    clen = np.asarray(data.ctx_len)
    anchor = ctx[np.arange(len(ctx)), np.maximum(clen - 1, 0)]
    where = np.searchsorted(uniq, anchor)
    in_map = (where < len(uniq)) & (uniq[np.clip(where, 0, len(uniq) - 1)] == anchor)
    print(f"successor sets from {source}: {in_map.mean():.1%} of {args.split} rows",
          flush=True)

    pos = np.asarray(data.pos_pool)
    exclude_own = args.exclude_own or args.holdout

    def succ_of(i: int) -> np.ndarray:
        if not in_map[i]:
            return np.empty(0, dtype=np.int64)
        s = sets[where[i]]
        return s[s != pos[i]] if exclude_own else s

    rows = np.sort(np.random.default_rng(args.seed).permutation(
        np.flatnonzero(in_map))[:args.rows])
    result = evaluate(model, data, rows, pool_artist, emb, spaces, succ_of, args.device)
    result.update({"run": run.name, "split": args.split, "succ_from": source,
                   "exclude_own": exclude_own})

    print(f"\n{run.name}   |S| median {result['set_median']:.0f} "
          f"mean {result['set_mean']:.1f}   allowed {result['allowed']:,.0f}   "
          f"n {result['n']:,}")
    print(f"{'':14s}" + "".join(f"{'hit@' + str(k):>9s}" for k in KS))
    for name, s in result["scores"].items():
        print(f"{name:14s}" + "".join(f"{s[f'hit@{k}']:9.4f}" for k in KS))
    ranks = result.pop("_rank_model", None)
    (run / "successors.json").write_text(json.dumps(result, indent=1))
    if args.dump and ranks is not None:
        np.savez(run / "successor_ranks.npz", rows=rows, rank=np.asarray(ranks))
    print(f"\nwrote {run / 'successors.json'}")


if __name__ == "__main__":
    main()
