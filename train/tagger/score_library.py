"""Score a music library with the vibe tagger.

Reads a TSV of (id, artist, title, mbid, year), fetches AcousticBrainz low-level
features for the MBIDs (batched, cached, no audio), and writes per-track axis
probabilities.

    python -m train.tagger.score_library --tracks library.tsv \
        --meta prep/meta.json --run runs_tagger/jamendo/tagger.pt --out library_tags.csv
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from data.tags.build_jamendo import flatten
from train.common.nets import Net

API = "https://acousticbrainz.org/api/v1/low-level"
UA = {"User-Agent": "spica-transitions/0.1 (local research)"}
BATCH = 25


def fetch(mbids: list[str], cache: Path, workers: int = 8) -> dict[str, dict]:
    cache.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(cache)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS ll (mbid TEXT PRIMARY KEY, payload TEXT)")
    con.commit()
    have = {r[0]: r[1] for r in con.execute("select mbid, payload from ll")}
    todo = [m for m in mbids if m not in have]
    print(f"mbids {len(mbids):,}  cached {len(have):,}  todo {len(todo):,}", flush=True)

    def one(batch: list[str]):
        q = urllib.parse.urlencode({"recording_ids": ";".join(batch)})
        req = urllib.request.Request(f"{API}?{q}", headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode())
        except (OSError, ValueError):
            return {}

    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for data in pool.map(one, batches):
            with con:
                for m in data:
                    entry = data[m]
                    payload = json.dumps(entry[min(entry)]) if entry else ""
                    con.execute("insert or replace into ll values (?,?)", (m, payload))
            done += 1
            if done % 25 == 0:
                print(f"  batches {done}/{len(batches)}", flush=True)
    have = {r[0]: r[1] for r in con.execute("select mbid, payload from ll")}
    con.close()
    return {m: json.loads(p) for m, p in have.items() if p}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="/tmp/opencode/library_ll.sqlite")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    meta = json.loads(Path(args.meta).read_text())
    cols = [c[3:] for c in meta["lowlevel"]["columns"]]
    mean = np.asarray(meta["lowlevel_mean"], dtype=np.float32)
    std = np.asarray(meta["lowlevel_std"], dtype=np.float32)

    rows = [l.split("\t") for l in Path(args.tracks).read_text().splitlines()[1:]]
    mbids = sorted({r[3] for r in rows if len(r) > 3 and r[3]})
    ll = fetch(mbids, Path(args.cache), args.workers)

    ckpt = torch.load(args.run, map_location="cpu", weights_only=False)
    state, axes = ckpt["state"], ckpt["axes"]
    d_in, d_out = state["net.0.weight"].shape[1], state["net.6.weight"].shape[0]
    model = Net(d_in, d_out, dropout=ckpt["args"]["dropout"])
    model.load_state_dict(state)
    model.eval()

    kept, X, out_rows = [], [], []
    for r in rows:
        if len(r) < 4 or not r[3] or r[3] not in ll:
            continue
        flat = flatten(ll[r[3]])
        if any(c not in flat for c in cols):
            continue
        X.append([flat[c] for c in cols])
        out_rows.append(r)
        kept.append(r[3])
    X = np.asarray(X, dtype=np.float32)
    X = np.clip((X - mean) / std, -10.0, 10.0)
    X = np.nan_to_num(X, nan=0.0, posinf=10.0, neginf=-10.0)
    with torch.no_grad():
        P = torch.sigmoid(model(torch.from_numpy(X))).numpy()
    print(f"scored {len(X):,} of {len(rows):,} tracks ({len(X)/len(rows):.1%})", flush=True)

    with open(args.out, "w") as f:
        f.write("\t".join(["id", "artist", "title", "year", "mbid"] + axes) + "\n")
        for r, p in zip(out_rows, P):
            year = r[4] if len(r) > 4 else ""
            f.write("\t".join([r[0], r[1], r[2], year, r[3]]
                               + [f"{v:.4f}" for v in p]) + "\n")

    print(f"\n{'axis':13s} {'mean':>6s} {'>0.5':>7s}")
    for j, ax in enumerate(axes):
        print(f"{ax:13s} {P[:, j].mean():6.3f} {np.mean(P[:, j] > 0.5):7.1%}")

    names = ["Interpol", "Morrissey", "Arcade Fire", "Jane", "Maserati", "Metronomy",
             "alt-J", "Bajofondo", "De Lux", "Smashing Pumpkins", "Iron Maiden"]
    print("\nknown tracks (instrumental is the axis to watch):")
    hdr = f"{'artist':22s} {'title':26s} " + " ".join(f"{a[:5]:>5s}" for a in axes)
    print(hdr)
    for r, p in zip(out_rows, P):
        if any(n.lower() in r[1].lower() for n in names):
            print(f"{r[1][:22]:22s} {r[2][:26]:26s} " + " ".join(f"{v:5.2f}" for v in p))
    print("->", args.out)


if __name__ == "__main__":
    main()
