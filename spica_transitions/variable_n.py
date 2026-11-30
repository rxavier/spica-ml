"""Variable-N context experiment.

Trains the numeric context MLP on data/final/context. Compares fixed N with
random N in 1..6 and optional negative resampling. Evaluation slices the last N
context tracks from the stored Nmax=6 groups.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .context import ContextMLP, _baselines, _metrics

ROOT = Path(__file__).resolve().parent.parent
CONTEXT = ROOT / "data" / "final" / "context"
OUT = ROOT / "data" / "final" / "experiments"


def load(split: str):
    df = pl.read_parquet(CONTEXT / f"{split}.parquet")
    ctx = np.clip(np.asarray(df["ctx"].to_list(), np.float32), -3, 3)
    pos = np.clip(np.asarray(df["pos"].to_list(), np.float32), -3, 3)
    negs = np.clip(np.asarray(df["negs"].to_list(), np.float32), -3, 3)
    sources = np.asarray(df["source"].to_list())
    return ctx, pos, negs, sources


@torch.no_grad()
def evaluate(model, ctx, pos, negs, n: int, batch: int = 512):
    model.eval()
    cand = np.concatenate([pos[:, None, :], negs], axis=1)
    ranks = []
    for start in range(0, len(ctx), batch):
        c = torch.from_numpy(ctx[start:start + batch, -n:, :])
        k = torch.from_numpy(cand[start:start + batch])
        s = model(c, k)
        r = (s > s[:, :1]).sum(1).cpu().numpy() + 1
        ranks.append(r)
    return np.concatenate(ranks)


def run(mode: str, n: int, neg_sample: int, epochs: int, exclude_mb: bool,
        seed: int = 42) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(min(16, torch.get_num_threads() or 16))

    tr_ctx, tr_pos, tr_negs, tr_src = load("train")
    va_ctx, va_pos, va_negs, va_src = load("val")
    te_ctx, te_pos, te_negs, te_src = load("test")
    if exclude_mb:
        keep = tr_src != "mb"
        tr_ctx, tr_pos, tr_negs = tr_ctx[keep], tr_pos[keep], tr_negs[keep]
        print(f"train groups without MB: {len(tr_ctx):,}", flush=True)

    model = ContextMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(seed)
    best = -1.0
    best_state = None
    tag = f"{mode}-n{n}-neg{neg_sample}" + ("-no-mb" if exclude_mb else "")
    print(f"=== {tag}: train {len(tr_ctx):,} / val {len(va_ctx):,} / test {len(te_ctx):,}", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(tr_ctx))
        total = 0.0
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            use_n = int(rng.integers(1, 7)) if mode == "random" else n
            cols = (rng.choice(tr_negs.shape[1], neg_sample, replace=False)
                    if neg_sample < tr_negs.shape[1]
                    else np.arange(tr_negs.shape[1]))
            c = torch.from_numpy(tr_ctx[idx, -use_n:, :])
            neg = torch.from_numpy(tr_negs[idx][:, cols, :])
            cand = torch.cat([torch.from_numpy(tr_pos[idx]).unsqueeze(1), neg], dim=1)
            scores = model(c, cand)
            target = torch.zeros(len(idx), dtype=torch.long)
            loss = loss_fn(scores, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        val_scores = [_metrics(evaluate(model, va_ctx, va_pos, va_negs, k))["mrr"]
                      for k in range(1, 7)]
        val_mrr = float(np.mean(val_scores))
        print(f"epoch {epoch}: loss {total/len(tr_ctx):.4f} val mean MRR {val_mrr:.4f} "
              f"({' '.join(f'{x:.3f}' for x in val_scores)})", flush=True)
        if val_mrr > best:
            best = val_mrr
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    out = {"tag": tag, "train": int(len(tr_ctx)), "best_val_mean_mrr": best, "n": {}}
    for k in (1, 3, 6):
        ranks = evaluate(model, te_ctx, te_pos, te_negs, k)
        out["n"][str(k)] = {"all": _metrics(ranks)}
        for source in sorted(set(te_src)):
            mask = te_src == source
            out["n"][str(k)][source] = _metrics(ranks[mask])
        clean = te_src != "mb"
        out["n"][str(k)]["non_mb"] = _metrics(ranks[clean])
    # baselines, independent of N
    ctx_eval, pos_eval, negs_eval = te_ctx, te_pos, te_negs
    bpm_key, rnd = _baselines(ctx_eval, pos_eval, negs_eval)
    out["bpm_key"], out["random"] = bpm_key, rnd
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(out, indent=2))
    for k, row in out["n"].items():
        print(f"  N={k}: all {row['all']['mrr']:.4f} hit@1 {row['all']['hit@1']:.3f} "
              f"non-MB {row['non_mb']['mrr']:.4f} "
              + " ".join(f"{s}={row[s]['mrr']:.3f}" for s in ("kexp", "deezer", "lb", "mb") if s in row))
    print(f"  bpm/key {bpm_key['mrr']:.4f}  random {rnd['mrr']:.4f}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("fixed", "random"), default="random")
    p.add_argument("--n", type=int, default=6)
    p.add_argument("--neg-sample", type=int, default=15)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--exclude-mb", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("all", nargs="?", default=None)
    args = p.parse_args()
    runs = []
    if args.all:
        runs = [
            ("fixed", 1, 15, False),
            ("fixed", 3, 15, False),
            ("fixed", 6, 15, False),
            ("random", 6, 8, False),
            ("random", 6, 15, False),
            ("random", 6, 8, True),
        ]
    else:
        runs = [(args.mode, args.n, args.neg_sample, args.exclude_mb)]
    results = []
    for mode, n, neg, no_mb in runs:
        results.append(run(mode, n, neg, args.epochs, no_mb, args.seed))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {OUT / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
