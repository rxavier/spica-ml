"""Train the vibe tagger: 377 low-level features -> masked binary axes.

    python -m train.tagger.train_tags --data tags.npz --out runs/tagger/v1 \
        --device cuda

Masked BCE: each source only contributes the axes it defines. Splits are grouped
by artist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train.common.metrics import average_precision, roc_auc
from train.common.nets import Net, predict
from train.common.splits import split_by_artist


def load(paths: list[str]) -> dict:
    parts = [np.load(p, allow_pickle=False) for p in paths]
    out = {}
    for k in ("X", "Y", "M"):
        out[k] = np.concatenate([p[k] for p in parts])
    for k in ("artist", "source", "mbid"):
        out[k] = np.concatenate([p[k] for p in parts])
    out["axes"] = [str(a) for a in parts[0]["axes"]]
    return out


def evaluate(model, X, Y, M, axes, device, batch=2048):
    logits = predict(model, X, device, batch)
    p = 1.0 / (1.0 + np.exp(-logits))
    res = {}
    for j, ax in enumerate(axes):
        sel = M[:, j] > 0.5
        if sel.sum() < 10:
            continue
        res[ax] = {
            "n": int(sel.sum()),
            "pos": float((Y[sel, j] > 0.5).mean()),
            "auc": roc_auc(Y[sel, j], p[sel, j]),
            "ap": average_precision(Y[sel, j], p[sel, j]),
        }
    return res, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--axes", nargs="*", default=None,
                    help="subset of axes to train; default all in the table")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    d = load(args.data)
    X, Y, M = d["X"], d["Y"], d["M"]
    axes = d["axes"]
    if args.axes:
        keep = [axes.index(a) for a in args.axes if a in axes]
        missing = [a for a in args.axes if a not in axes]
        if missing:
            raise SystemExit(f"unknown axes: {missing}")
        Y, M, axes = Y[:, keep], M[:, keep], [axes[i] for i in keep]
    print(f"rows {len(X):,}  axes {len(axes)}  "
          f"sources {dict(zip(*np.unique(d['source'], return_counts=True)))}")

    tr, va, te = split_by_artist(d["artist"], args.seed)
    print(f"split train {tr.sum():,} val {va.sum():,} test {te.sum():,}")

    pos = (M[tr] * Y[tr]).sum(0)
    neg = (M[tr] * (1 - Y[tr])).sum(0)
    pos_weight = torch.tensor(np.clip(neg / np.maximum(pos, 1), 1.0, 50.0),
                              dtype=torch.float32, device=args.device)
    print("pos_weight:", dict(zip(axes, np.round(pos_weight.cpu().numpy(), 1))))

    Xt = torch.from_numpy(X[tr]).to(args.device)
    Yt = torch.from_numpy(Y[tr]).to(args.device)
    Mt = torch.from_numpy(M[tr]).to(args.device)
    model = Net(X.shape[1], len(axes), dropout=args.dropout).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best, stale, best_state = -1.0, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), device=args.device)
        total = 0.0
        for i in range(0, len(Xt), args.batch):
            idx = perm[i:i + args.batch]
            logits = model(Xt[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, Yt[idx], reduction="none", pos_weight=pos_weight)
            loss = (loss * Mt[idx]).sum() / Mt[idx].sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        va_res, _ = evaluate(model, X[va], Y[va], M[va], axes, args.device)
        aucs = [v["auc"] for v in va_res.values() if np.isfinite(v["auc"])]
        score = float(np.mean(aucs)) if aucs else 0.0
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:3d} loss {total / tr.sum():.3f} "
                  f"val mean auc {score:.4f}", flush=True)
        if score > best:
            best, stale = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stop at {epoch}, best val mean auc {best:.4f}")
                break

    model.load_state_dict(best_state)
    te_res, _ = evaluate(model, X[te], Y[te], M[te], axes, args.device)
    print("\nheld-out per axis:")
    for ax, v in te_res.items():
        print(f"  {ax:13s} n {v['n']:6,d} pos {v['pos']:.1%}  auc {v['auc']:.3f}  ap {v['ap']:.3f}")
    print(f"mean auc {np.nanmean([v['auc'] for v in te_res.values()]):.4f}")

    torch.save({"state": model.state_dict(), "axes": axes, "args": vars(args),
                "mean": None, "std": None}, out / "tagger.pt")
    (out / "results.json").write_text(json.dumps(
        {"val": va_res, "test": te_res, "axes": axes, "best_val_mean_auc": best}, indent=1))
    print("->", out / "tagger.pt")


if __name__ == "__main__":
    main()
