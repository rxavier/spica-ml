"""Score a library with the Spotify-attribute student.

    python -m train.tagger.score_spotify --tracks library.tsv --meta prep/meta.json \
        --run runs_tagger/spotify/student.pt --out library_spotify.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from train.common.nets import Reg, predict

from .ab import fetch, flatten


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/tmp/spica-library-ll.sqlite")
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text())
    cols = [c[3:] for c in meta["lowlevel"]["columns"]]
    mean = np.asarray(meta["lowlevel_mean"], dtype=np.float32)
    std = np.asarray(meta["lowlevel_std"], dtype=np.float32)

    rows = [line.split("\t") for line in Path(args.tracks).read_text().splitlines()[1:]]
    mbids = sorted({r[3] for r in rows if len(r) > 3 and r[3]})
    ll = fetch(mbids, Path(args.cache))

    ckpt = torch.load(args.run, map_location="cpu", weights_only=False)
    targets = ckpt["targets"]
    ym = np.asarray(ckpt["ym"], dtype=np.float32)
    ys = np.asarray(ckpt["ys"], dtype=np.float32)
    state = ckpt["state"]
    d_in = state["net.0.weight"].shape[1]
    model = Reg(d_in, len(targets), dropout=ckpt["args"]["dropout"])
    model.load_state_dict(state)
    model.eval()

    X, out_rows = [], []
    for r in rows:
        if len(r) < 4 or not r[3] or r[3] not in ll:
            continue
        flat = flatten(ll[r[3]])
        if any(c not in flat for c in cols):
            continue
        X.append([flat[c] for c in cols])
        out_rows.append(r)
    X = np.asarray(X, dtype=np.float32)
    X = np.clip((X - mean) / std, -10.0, 10.0)
    X = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)
    P = predict(model, X, "cpu") * ys + ym
    print(f"scored {len(X):,} of {len(rows):,} tracks ({len(X) / len(rows):.1%})", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "artist", "title", "year", "mbid"] + targets)
        for r, p in zip(out_rows, P):
            year = r[4] if len(r) > 4 else ""
            w.writerow([r[0], r[1], r[2], year, r[3]] + [f"{v:.4f}" for v in p])

    print(f"\n{'target':16s} {'mean':>7s} {'median':>7s}")
    for j, t in enumerate(targets):
        print(f"{t:16s} {P[:, j].mean():7.3f} {np.median(P[:, j]):7.3f}")

    names = [
        "Maserati",
        "Interpol",
        "Morrissey",
        "Arcade Fire",
        "Bajofondo",
        "Metronomy",
        "alt-J",
        "De Lux",
        "Smashing Pumpkins",
        "Iron Maiden",
    ]
    print("\nknown tracks:")
    print(f"{'artist':20s} {'title':24s} " + " ".join(f"{t[:5]:>5s}" for t in targets))
    for r, p in zip(out_rows, P):
        if any(n.lower() in r[1].lower() for n in names):
            print(f"{r[1][:20]:20s} {r[2][:24]:24s} " + " ".join(f"{v:5.2f}" for v in p))
    print("->", args.out)


if __name__ == "__main__":
    main()
