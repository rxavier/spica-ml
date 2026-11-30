"""Context next-track model: previous N tracks -> the next one.

Uses only the features Spica can compute at inference: bpm, key, energy, the
ten heads (moods, danceability, timbre, voice), plus metadata. Contexts are
built from KEXP shows and the public playlist corpus; the model is a tiny
set-context MLP, so CPU inference stays cheap.

This is the recomposition experiment: does a context of N tracks beat the
last-track (N=1) pair model, shuffle, and bpm/key?
"""

from __future__ import annotations

import argparse
import json
import math
import random
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from . import config

CTX = 5
K = 15
FEATURES = [
    "bpm_norm", "camelot", "key_sin", "key_cos", "energy",
    "mood_aggressive", "mood_happy", "mood_sad", "mood_relaxed",
    "mood_party", "mood_acoustic", "mood_electronic",
    "danceability_hl", "timbre", "vocal",
]
F = len(FEATURES)
OUT = config.ROOT / "data" / "context"
MOODS = ["mood_aggressive", "mood_happy", "mood_sad", "mood_relaxed",
         "mood_party", "mood_acoustic", "mood_electronic"]

MAJOR = {"B": 1, "F#": 2, "Gb": 2, "Db": 3, "C#": 3, "Ab": 4, "G#": 4, "Eb": 5,
         "D#": 5, "Bb": 6, "A#": 6, "F": 7, "C": 8, "G": 9, "D": 10, "A": 11, "E": 12}
MINOR = {"Ab": 1, "G#": 1, "Eb": 2, "D#": 2, "Bb": 3, "A#": 3, "F": 4, "C": 5,
         "G": 6, "D": 7, "A": 8, "E": 9, "B": 10, "F#": 11, "Gb": 11, "Db": 12, "C#": 12}


def _camelot(key, scale):
    if not key:
        return None
    return (MAJOR if (scale or "").lower().startswith("maj") else MINOR).get(key)


def _artist_key(value: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _feature(row, dance: str, vocal: str) -> list[float] | None:
    try:
        bpm = float(row["bpm"])
        camelot = _camelot(row["key"], row["key_scale"])
        if camelot is None:
            return None
        values = [
            bpm / 200.0, camelot / 12.0,
            math.sin(2 * math.pi * camelot / 12), math.cos(2 * math.pi * camelot / 12),
            float(row["energy"]),
        ] + [float(row[m]) for m in MOODS] + [
            float(row[dance]), float(row["timbre"]), float(row[vocal]),
        ]
        return [min(3.0, max(-3.0, v)) for v in values]
    except (TypeError, ValueError, KeyError):
        return None


def _kexp_sequences() -> list[dict]:
    import sqlite3
    conn = sqlite3.connect(f"file:{config.DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    plays = pl.read_database(
        "SELECT id, airdate_ts, show_id, recording_id, artist FROM plays "
        "WHERE is_music=1 AND recording_id IS NOT NULL AND recording_id!='' "
        "AND airdate_ts >= strftime('%s','2020-01-01') "
        "AND airdate_ts < strftime('%s','2023-01-01')", conn)
    low = pl.read_parquet(config.AB_DIR / "features.parquet")
    high = pl.read_parquet(config.AB_DIR / "highlevel.parquet").rename(
        {"hl_danceability": "danceability_hl", "instrumental": "vocal"})
    df = plays.join(low, left_on="recording_id", right_on="mbid", how="inner")
    df = df.join(high, left_on="recording_id", right_on="mbid", how="inner")
    df = df.filter(pl.col("bpm").is_not_null() & pl.col("key").is_not_null()
                   & pl.col("energy").is_not_null())
    rows = []
    for r in df.iter_rows(named=True):
        feat = _feature(r, "danceability_hl", "vocal")
        if feat is not None:
            rows.append({"id": r["recording_id"], "artist": _artist_key(r["artist"]),
                         "feat": feat, "ts": r["airdate_ts"], "show": r["show_id"]})
    rows.sort(key=lambda x: (x["show"], x["ts"]))
    sequences = []
    current = []
    last_show = None
    last_ts = None
    for row in rows:
        if (row["show"] != last_show or (last_ts is not None and row["ts"] - last_ts > 900)):
            if len(current) >= 2:
                sequences.append(current)
            current = []
        current.append(row)
        last_show, last_ts = row["show"], row["ts"]
    if len(current) >= 2:
        sequences.append(current)
    out = []
    for seq in sequences:
        split = "test" if seq[0]["ts"] >= 1640995200 else "train"
        if split == "train" and zlib.crc32(str(seq[0]["show"]).encode()) % 20 == 0:
            split = "val"
        out.append({"split": split, "domain": "kexp", "seq_id": str(seq[0]["show"]), "rows": seq})
    return out


def _corpus_sequences() -> list[dict]:
    import sqlite3
    conn = sqlite3.connect(f"file:{config.DATA / 'corpus.sqlite'}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    tracks = pl.read_database(
        "SELECT pt.playlist_id, pt.position, pt.mbid, pt.artist, p.source "
        "FROM playlist_tracks pt JOIN playlists p ON p.id=pt.playlist_id "
        "WHERE pt.mbid IS NOT NULL AND pt.mbid != ''", conn)
    low = pl.read_parquet(config.AB_DIR / "corpus_features.parquet").rename(
        {"danceability_right": "danceability_hl", "voice_instrumental": "vocal"})
    df = tracks.join(low, left_on="mbid", right_on="mbid", how="inner")
    df = df.filter(pl.col("bpm").is_not_null() & pl.col("key").is_not_null()
                   & pl.col("energy").is_not_null())
    by_playlist = defaultdict(list)
    for r in df.sort(["playlist_id", "position"]).iter_rows(named=True):
        feat = _feature(r, "danceability_hl", "vocal")
        if feat is not None:
            by_playlist[r["playlist_id"]].append(
                {"id": r["mbid"], "artist": _artist_key(r["artist"]), "feat": feat,
                 "source": r["source"]})
    out = []
    for pid, rows in by_playlist.items():
        if len(rows) < 2:
            continue
        h = zlib.crc32(str(pid).encode()) % 10
        split = "train" if h < 8 else ("val" if h == 8 else "test")
        out.append({"split": split, "domain": rows[0]["source"], "seq_id": str(pid), "rows": rows})
    return out


def _groups(sequences: list[dict], split: str, k: int = K) -> list[dict]:
    selected = [s for s in sequences if s["split"] == split]
    pools = defaultdict(list)
    for s in selected:
        for row in s["rows"]:
            pools[s["domain"]].append(row)
    rng = random.Random(42)
    out = []
    for s in selected:
        rows = s["rows"]
        if len(rows) <= CTX:
            continue
        for i in range(CTX, len(rows)):
            ctx = rows[i - CTX:i]
            pos = rows[i]
            ctx_ids = {r["id"] for r in ctx}
            ctx_artists = {r["artist"] for r in ctx}
            if pos["id"] in ctx_ids or pos["artist"] in ctx_artists:
                continue
            pool = pools[s["domain"]]
            negs = []
            forbidden = ctx_artists | {pos["artist"]}
            for _ in range(k):
                for _attempt in range(40):
                    cand = rng.choice(pool)
                    if (cand["id"] not in ctx_ids and cand["id"] != pos["id"]
                            and cand["artist"] not in forbidden):
                        break
                else:
                    continue
                negs.append(cand)
            if len(negs) < k:
                continue
            out.append({
                "split": split, "domain": s["domain"], "seq_id": s["seq_id"],
                "ctx": [r["feat"] for r in ctx], "pos": pos["feat"],
                "negs": [r["feat"] for r in negs],
                "neg_ids": [r["id"] for r in negs],
                "ctx_ids": list(ctx_ids), "pos_id": pos["id"],
            })
    return out


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sequences = _kexp_sequences() + _corpus_sequences()
    for split in ("train", "val", "test"):
        groups = _groups(sequences, split)
        path = OUT / f"{split}.parquet"
        pl.DataFrame(groups).write_parquet(path)
        domains = pl.DataFrame(groups)["domain"].value_counts() if groups else None
        print(f"{split}: {len(groups):,} groups -> {path}", flush=True)
        if domains is not None:
            print(domains, flush=True)


# ------------------------------------------------------------------ model

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
except ImportError:  # pragma: no cover
    torch = None


class ContextMLP(nn.Module if torch else object):
    def __init__(self, f: int = F):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7 * f, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, ctx, cand):
        mean = ctx.mean(1)
        mx = ctx.max(1).values
        first = ctx[:, 0]
        last = ctx[:, -1]
        B, N, _ = cand.shape
        e = lambda x: x.unsqueeze(1).expand(B, N, x.shape[-1])
        x = torch.cat([e(mean), e(mx), e(first), e(last), cand,
                       cand - e(mean), cand - e(last)], dim=-1)
        return self.net(x).squeeze(-1)


def _arrays(path: Path):
    df = pl.read_parquet(path)
    if not df.height:
        return None
    ctx = np.asarray(df["ctx"].to_list(), np.float32)
    pos = np.asarray(df["pos"].to_list(), np.float32)
    negs = np.asarray(df["negs"].to_list(), np.float32)
    return ctx, pos, negs, df


def _metrics(ranks):
    ranks = np.asarray(ranks, float)
    ndcg = np.where(ranks <= 5, 1.0 / np.log2(ranks + 1), 0.0)
    return {"n": len(ranks), "mrr": float((1 / ranks).mean()),
            "hit@1": float((ranks <= 1).mean()), "hit@5": float((ranks <= 5).mean()),
            "ndcg@5": float(ndcg.mean())}


def _baselines(ctx, pos, negs):
    # bpm/key from the last context track
    last = ctx[:, -1]
    cand = np.concatenate([pos[:, None, :], negs], axis=1)
    bpm = cand[:, :, 0] * 200.0
    cam = cand[:, :, 1] * 12.0
    lb, lc = last[:, 0] * 200.0, last[:, 1] * 12.0
    d = np.minimum(np.abs(cam - lc[:, None]), 12 - np.abs(cam - lc[:, None]))
    score = -(np.abs(bpm - lb[:, None]) / 20.0 + d / 2.0)
    rank = (score > score[:, :1]).sum(1) + 1
    rng = np.random.default_rng(0)
    rscore = rng.random(score.shape)
    rrank = (rscore > rscore[:, :1]).sum(1) + 1
    return _metrics(rank), _metrics(rrank)


def train(epochs: int = 12, batch: int = 256, lr: float = 1e-3) -> None:
    if torch is None:
        raise SystemExit("torch is required")
    train = _arrays(OUT / "train.parquet")
    val = _arrays(OUT / "val.parquet")
    test = _arrays(OUT / "test.parquet")
    if train is None or val is None or test is None:
        raise SystemExit("build the context dataset first")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx, pos, negs, _ = train
    vctx, vpos, vnegs, _ = val
    model = ContextMLP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.permutation(len(ctx))
        total = 0.0
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            c = torch.from_numpy(ctx[idx]).to(device)
            p = torch.from_numpy(pos[idx]).to(device)
            n = torch.from_numpy(negs[idx]).to(device)
            cand = torch.cat([p.unsqueeze(1), n], dim=1)
            scores = model(c, cand)
            target = torch.zeros(len(idx), dtype=torch.long, device=device)
            loss = Fn.cross_entropy(scores, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        vc = torch.from_numpy(vctx).to(device)
        vp = torch.from_numpy(vpos).to(device)
        vn = torch.from_numpy(vnegs).to(device)
        vcand = torch.cat([vp.unsqueeze(1), vn], dim=1)
        with torch.no_grad():
            vs = model(vc[:, -CTX:], vcand)
        vr = (vs > vs[:, :1]).sum(1).cpu().numpy() + 1
        m = _metrics(vr)
        print(f"epoch {epoch}: loss {total/len(ctx):.4f} val MRR {m['mrr']:.4f} "
              f"hit@1 {m['hit@1']:.3f}", flush=True)
        if m["mrr"] > best:
            best = m["mrr"]
            torch.save(model.state_dict(), OUT / "model.pt")
    model.load_state_dict(torch.load(OUT / "model.pt", map_location=device))
    model.eval()
    ctx, pos, negs, df = test
    cand = torch.from_numpy(np.concatenate([pos[:, None, :], negs], axis=1)).to(device)
    cbase = ctx[:, -CTX:]
    bpm_key, rnd = _baselines(ctx, pos, negs)
    print(f"\nTEST baseline bpm/key: {bpm_key}")
    print(f"TEST baseline random : {rnd}")
    results = {"bpm_key": bpm_key, "random": rnd, "by_domain": {}}
    for domain in sorted(df["domain"].unique().to_list()):
        mask = (df["domain"] == domain).to_numpy()
        sub_ctx = ctx[mask]
        sub_cand = cand[torch.from_numpy(mask).to(device)]
        rows = {}
        for n in (1, 3, CTX):
            with torch.no_grad():
                s = model(torch.from_numpy(sub_ctx[:, -n:]).to(device), sub_cand)
            r = (s > s[:, :1]).sum(1).cpu().numpy() + 1
            rows[f"N={n}"] = _metrics(r)
        print(f"{domain}: {json.dumps(rows)}")
        results["by_domain"][domain] = rows
    with torch.no_grad():
        s = model(torch.from_numpy(ctx[:, -CTX:]).to(device), cand)
    r = (s > s[:, :1]).sum(1).cpu().numpy() + 1
    results["all"] = _metrics(r)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nall: {results['all']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build", "train"))
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.command == "build":
        build()
    else:
        train(epochs=args.epochs)


if __name__ == "__main__":
    main()
