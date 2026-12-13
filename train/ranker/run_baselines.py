"""Baselines on the same pooled candidate sets as the model."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config
from . import eval as evaluate
from .data.dataset import SplitData

METHODS = ("random", "popularity", "ll_cosine")


def scores_for(data: SplitData, method: str, keys: int, seed: int, limit: int):
    rows = np.arange(len(data))
    if limit:
        rows = rows[:limit]
    rng = np.random.default_rng(seed)

    train_pos = np.asarray(
        np.load(config.PREP / "splits" / "train" / "pos_pool.i32.npy", mmap_mode="r")
    )
    plays = np.log1p(
        np.bincount(train_pos[train_pos >= 0], minlength=int(data.meta["pool"]["rows"]))
    )

    by_source = evaluate._by_source(data, rows)
    loader = DataLoader(torch.utils.data.Subset(data, rows), batch_size=128, shuffle=False)
    out = []
    seen = 0
    for batch in loader:
        n = batch["pos_artist"].shape[0]
        batch_rows = rows[seen : seen + n]
        seen += n
        if method == "random":
            out.append(rng.random((n, keys + 1)))
            continue
        src = np.asarray(data.source)[batch_rows]
        picks = np.stack(
            [
                rng.choice(by_source[int(s)], size=keys, replace=len(by_source[int(s)]) < keys)
                for s in src
            ]
        )
        cand_ids = np.asarray(data.pos_pool)[picks]
        true_ids = np.asarray(data.pos_pool)[batch_rows]
        if method == "popularity":
            s = np.column_stack([plays[np.maximum(true_ids, 0)], plays[np.maximum(cand_ids, 0)]])
        else:
            ll = np.asarray(data.lowlevel, dtype=np.float32)
            ll = np.clip((ll - data.ll_mean) / data.ll_std, -10.0, 10.0)
            ctx = np.asarray(data.ctx_pool)[batch_rows]
            clen = np.asarray(data.ctx_len)[batch_rows]
            m = (np.arange(config.N_CTX)[None, :] < clen[:, None]).astype(np.float32)
            ctx_ll = ll[np.maximum(ctx, 0)]
            mean = (ctx_ll * m[..., None]).sum(1) / np.clip(m.sum(1, keepdims=True), 1, None)

            def unit(x):
                norm = np.linalg.norm(x, axis=-1, keepdims=True)
                return x / np.clip(norm, 1e-9, None)

            s = np.column_stack(
                [
                    (unit(ll[np.maximum(true_ids, 0)]) * unit(mean)).sum(-1),
                    (unit(ll[np.maximum(cand_ids, 0)]) * unit(mean)[:, None, :]).sum(-1),
                ]
            )
        own = cand_ids == true_ids[:, None]
        s[:, 1:] = np.where(own, -np.inf, s[:, 1:])
        out.append(s)
    return np.concatenate(out), rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test"])
    ap.add_argument("--keys", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    results = []
    for method in METHODS:
        for split in args.splits:
            data = SplitData(split)
            scores, rows = scores_for(data, method, args.keys, args.seed, args.limit)
            result = evaluate.stratified(scores, data, rows)
            result["split"], result["scorer"] = split, method
            result["candidates"] = args.keys + 1
            results.append(result)
            o = result["overall"]
            print(
                f"{method:11s} {split:5s} r@1 {o['r@1']:.4f} "
                f"ndcg@10 {o['ndcg@10']:.4f} (chance {1 / (args.keys + 1):.4f})",
                flush=True,
            )

    out = config.run_dir("baselines")
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
