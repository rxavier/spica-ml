"""Gradient-boosted baseline for the Spotify-attribute targets.

    python -m train.tagger.train_gbdt --data spotify_tags.npz --out runs/tagger/gbdt

One LightGBM model per target, same artist-grouped split as the MLP, early
stopping on the validation rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from train.common.splits import split_by_artist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    d = np.load(args.data, allow_pickle=False)
    X, Y = d["X"], d["Y"].astype(np.float32)
    targets = [str(t) for t in d["targets"]]
    tr, va, te = split_by_artist(d["artist"], args.seed)
    print(f"rows {len(X):,} train {tr.sum():,} val {va.sum():,} test {te.sum():,}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res, boosters = {}, {}
    for j, t in enumerate(targets):
        params = {"objective": "regression", "metric": "l2",
                  "learning_rate": 0.05, "num_leaves": 63,
                  "min_data_in_leaf": 50, "feature_fraction": 0.8,
                  "bagging_fraction": 0.8, "bagging_freq": 1,
                  "num_threads": args.threads, "seed": args.seed,
                  "verbosity": -1}
        dtrain = lgb.Dataset(X[tr], label=Y[tr, j])
        dval = lgb.Dataset(X[va], label=Y[va, j], reference=dtrain)
        booster = lgb.train(params, dtrain, num_boost_round=3000,
                            valid_sets=[dval],
                            callbacks=[lgb.early_stopping(100, verbose=False)])
        p = booster.predict(X[te])
        yt = Y[te, j]
        e = p - yt
        sst = ((yt - yt.mean()) ** 2).sum()
        res[t] = {"mae": float(np.abs(e).mean()),
                  "r2": float(1 - (e ** 2).sum() / sst),
                  "r": float(np.corrcoef(yt, p)[0, 1]),
                  "trees": int(booster.best_iteration or booster.num_trees())}
        boosters[t] = booster
        print(f"  {t:16s} mae {res[t]['mae']:8.3f}  R2 {res[t]['r2']:6.3f}  "
              f"r {res[t]['r']:6.3f}  trees {res[t]['trees']}", flush=True)

    mean_r2 = float(np.mean([v["r2"] for v in res.values()]))
    print(f"mean R2 {mean_r2:.3f}")
    (out / "results.json").write_text(json.dumps(
        {"test": res, "mean_r2": mean_r2, "params": vars(args)}, indent=1))
    for t, m in boosters.items():
        m.save_model(str(out / f"{t}.txt"))
    print("->", out)


if __name__ == "__main__":
    main()
