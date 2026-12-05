"""sklearn-style classification report for the vibe tagger.

    python -m train.tagger.report --data msd_tags.npz jamendo_tags.npz \
        --run runs_tagger/v1/tagger.pt --split test

Multi-label, so the report is per axis plus micro/macro/weighted/samples
averages, computed only on the rows each source actually labels. Threshold is
0.5 on the predicted probability and 0.5 on the soft target.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from train.common.metrics import average_precision, roc_auc
from train.common.nets import Net
from train.common.splits import split_by_artist

from .train_tags import load


def counts(y_true, y_pred):
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return tp, fp, fn, tn, prec, rec, f1


def table(y, p, M, axes, title):
    print(f"\n{title}")
    print(f"{'':13s} {'precision':>9s} {'recall':>7s} {'f1-score':>8s} {'support':>8s}"
          f" {'AUC':>6s} {'AP':>6s}")
    rows, P, R, F, S = [], [], [], [], []
    T = np.zeros(4, dtype=np.int64)
    for j, ax in enumerate(axes):
        sel = M[:, j] > 0.5
        if sel.sum() == 0 or (y[sel, j] >= 0.5).sum() == 0:
            continue
        yt, yp = y[sel, j] >= 0.5, p[sel, j] >= 0.5
        tp, fp, fn, tn, prec, rec, f1 = counts(yt, yp)
        T += np.array([tp, fp, fn, tn])
        s = int(yt.sum())
        rows.append((ax, prec, rec, f1, s))
        P.append(prec); R.append(rec); F.append(f1); S.append(s)
        auc = roc_auc(y[sel, j], p[sel, j])
        ap = average_precision(y[sel, j], p[sel, j])
        print(f"{ax:13s} {prec:9.3f} {rec:7.3f} {f1:8.3f} {s:8d} {auc:6.3f} {ap:6.3f}")
    tp, fp, fn, tn = T
    micro = (tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0)
    micro_f1 = 2 * micro[0] * micro[1] / (micro[0] + micro[1]) if sum(micro) else 0.0
    S = np.asarray(S, dtype=float)
    print(f"{'micro avg':13s} {micro[0]:9.3f} {micro[1]:7.3f} {micro_f1:8.3f} {int(S.sum()):8d}")
    print(f"{'macro avg':13s} {np.mean(P):9.3f} {np.mean(R):7.3f} {np.mean(F):8.3f} {int(S.sum()):8d}")
    print(f"{'weighted avg':13s} {np.average(P, weights=S):9.3f} {np.average(R, weights=S):7.3f}"
          f" {np.average(F, weights=S):8.3f} {int(S.sum()):8d}")

    # hamming and subset accuracy over the masked matrix
    ok = M > 0.5
    wrong = ((y >= 0.5) != (p >= 0.5)) & ok
    hamming = wrong.sum() / ok.sum()
    exact = (~wrong.any(1)).mean()
    print(f"hamming loss {hamming:.4f}   subset accuracy {exact:.4f}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--run", required=True, help="tagger.pt")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.run, map_location="cpu", weights_only=False)
    state = ckpt["state"]
    d_in, d_out = state["net.0.weight"].shape[1], state["net.6.weight"].shape[0]
    model = Net(d_in, d_out, dropout=ckpt["args"]["dropout"])
    model.load_state_dict(state)
    model.eval()

    d = load(args.data)
    X, Y, M, axes = d["X"], d["Y"], d["M"], d["axes"]
    _, va, te = split_by_artist(d["artist"], ckpt["args"]["seed"])
    sel = va if args.split == "val" else te
    with torch.no_grad():
        p = torch.sigmoid(model(torch.from_numpy(X[sel]))).numpy()
    y, m = Y[sel], M[sel]

    table(y, p, m, axes, f"classification report ({args.split}, n={int(sel.sum()):,})")
    for src in np.unique(d["source"][sel]):
        s = d["source"][sel] == src
        table(y[s], p[s], m[s], axes, f"by source: {src} (n={int(s.sum()):,})")


if __name__ == "__main__":
    main()
