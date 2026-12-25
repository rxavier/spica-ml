"""Train a 377-dim student on Spotify's audio attributes.

    python -m train.tagger.train_spotify --data spotify_tags.npz --out runs/spotify/v1

Targets are continuous (valence, energy, danceability, instrumentalness,
acousticness, speechiness, liveness, tempo, loudness), so this is regression,
not classification. Targets are standardised for the loss and reported back in
their original units.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from train.common.nets import Reg, predict
from train.common.splits import split_by_artist


def metrics(y_true, y_pred):
    out = {}
    for j in range(y_true.shape[1]):
        yt, yp = y_true[:, j], y_pred[:, j]
        err = np.abs(yt - yp).mean()
        sst = ((yt - yt.mean()) ** 2).sum()
        r2 = 1 - ((yt - yp) ** 2).sum() / sst if sst > 0 else float("nan")
        r = float(np.corrcoef(yt, yp)[0, 1]) if yt.std() > 0 else float("nan")
        out[j] = {"mae": float(err), "r2": float(r2), "r": r}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--drop-targets",
        default="",
        help="comma-separated target names to omit (e.g. liveness,tempo,speechiness)",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    d = np.load(args.data, allow_pickle=False)
    X = d["X"]
    all_targets = [str(t) for t in d["targets"]]
    dropped = [t.strip() for t in args.drop_targets.split(",") if t.strip()]
    unknown = [t for t in dropped if t not in all_targets]
    if unknown:
        raise SystemExit(f"unknown targets to drop: {unknown}; available: {all_targets}")
    keep = [i for i, t in enumerate(all_targets) if t not in dropped]
    targets = [all_targets[i] for i in keep]
    Y = d["Y"].astype(np.float32)[:, keep]
    if dropped:
        print(f"dropped targets: {dropped}; training {targets}")
    vector_columns = [str(c) for c in d["vector_columns"]] if "vector_columns" in d.files else []
    vector_columns = [str(c) for c in d["vector_columns"]] if "vector_columns" in d.files else []
    tr, va, te = split_by_artist(d["artist"], args.seed)

    vector_mean = vector_std = None
    if vector_columns:
        # The low-level block arrives standardised from the dataset build. The
        # vector block is raw; use the stats carried by add_vectors (matching
        # the transitions ranker) when present, else train-split stats.
        n_low = X.shape[1] - len(vector_columns)
        if "vector_mean" in d.files and "vector_std" in d.files:
            vector_mean = d["vector_mean"].astype(np.float32)
            vector_std = d["vector_std"].astype(np.float32)
            if len(vector_mean) != len(vector_columns) or len(vector_std) != len(vector_columns):
                raise SystemExit("vector_mean/vector_std length does not match vector_columns")
            print("using vector stats carried by the dataset")
        else:
            vector_mean = X[tr, n_low:].mean(0)
            vector_std = X[tr, n_low:].std(0).clip(min=1e-6)
        X = X.copy()
        X[:, n_low:] = np.clip((X[:, n_low:] - vector_mean) / vector_std, -10.0, 10.0)
    print(
        f"rows {len(X):,}  train {tr.sum():,} val {va.sum():,} test {te.sum():,}"
        f"  inputs {X.shape[1]} ({len(vector_columns)} vector cols)"
    )
    print("target means:", {t: round(float(Y[:, i].mean()), 3) for i, t in enumerate(targets)})

    ym, ys = Y[tr].mean(0), Y[tr].std(0).clip(min=1e-6)
    Yn = (Y - ym) / ys
    Xt = torch.from_numpy(X[tr]).to(args.device)
    Yt = torch.from_numpy(Yn[tr]).to(args.device)
    model = Reg(X.shape[1], Y.shape[1], hidden=args.hidden, dropout=args.dropout).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.jsonl").open("a")
    best, stale, best_state = -1e9, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), device=args.device)
        total = 0.0
        for i in range(0, len(Xt), args.batch):
            idx = perm[i : i + args.batch]
            loss = nn.functional.mse_loss(model(Xt[idx]), Yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        pv = predict(model, X[va], args.device) * ys + ym
        m = metrics(Y[va], pv)
        r2 = float(np.nanmean([v["r2"] for v in m.values()]))
        log.write(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": total / tr.sum(),
                    "val_mean_r2": r2,
                    "val": {t: m[i]["r2"] for i, t in enumerate(targets)},
                }
            )
            + "\n"
        )
        log.flush()
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d} loss {total / tr.sum():.4f} val mean R2 {r2:.3f}", flush=True)
        if r2 > best:
            best, stale = r2, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stop at {epoch}, best val mean R2 {best:.3f}")
                break

    log.close()
    model.load_state_dict(best_state)
    pt = predict(model, X[te], args.device) * ys + ym
    m = metrics(Y[te], pt)
    print("\nheld-out per target:")
    for i, t in enumerate(targets):
        print(f"  {t:16s} mae {m[i]['mae']:8.3f}  R2 {m[i]['r2']:6.3f}  r {m[i]['r']:6.3f}")
    print(f"mean R2 {np.nanmean([v['r2'] for v in m.values()]):.3f}")

    payload = {
        "state": model.state_dict(),
        "targets": targets,
        "dropped_targets": dropped,
        "ym": ym.tolist(),
        "ys": ys.tolist(),
        "args": vars(args),
    }
    if vector_columns:
        payload.update(
            {
                "vector_columns": vector_columns,
                "vector_mean": vector_mean.tolist(),
                "vector_std": vector_std.tolist(),
            }
        )
    torch.save(payload, out / "student.pt")
    (out / "results.json").write_text(
        json.dumps(
            {
                "test": {targets[i]: m[i] for i in m},
                "best_val_mean_r2": best,
                "dropped_targets": dropped,
            },
            indent=1,
        )
    )
    print("->", out / "student.pt")


if __name__ == "__main__":
    main()
