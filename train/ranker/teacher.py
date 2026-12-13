"""ID teacher: PPMI + truncated SVD over the transition graph.

The teacher sees track identity only, so it can learn from every assembled
transition - including the ~90% the feature gate discards because one end lacks
acoustic features. Its embedding space encodes the sequential/coherence
structure of real programming: tracks that appear in the same sets end up
close; tracks that never follow each other end up far apart. That structure is
what gets distilled into the content encoder later.

    edges (mbid_a, mbid_b, n)
      -> symmetric co-occurrence counts
      -> PPMI                       (down-weights ubiquitous tracks)
      -> TruncatedSVD(d=256)         (dense embedding per recording)
      -> L2-normalised rows

Sanity check after the fit: the nearest neighbours of a track, by name, should
look like records a programmer would put next to it.

    python -m train.ranker.teacher --d 256

Memory: the PPMI matrix is ~1M x 1M with ~8M non-zeros (CSR, a few hundred MB);
the dense factors are ~1 GB each. Comfortably a desktop job, not the 14 GB box.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from . import config

EDGES = Path(config.WORK) / "teacher" / "edges.parquet"
OUT = Path(config.WORK) / "teacher" / "teacher_emb.npy"
NODES = Path(config.WORK) / "teacher" / "nodes.json"
# The assembled output tree (see teacher_edges.py: SPICA_RAW is the HF layout).
OUTPUT = Path(
    os.environ.get("SPICA_OUTPUT", Path(__file__).resolve().parents[2] / "data" / "data" / "output")
)
RESOLVED = OUTPUT / "tracks_resolved.parquet"
# The catalogue with names, for the neighbour sanity check only.
TRACKS = OUTPUT / "tracks.parquet"
# Val context rows, for the pooled successor evaluation.
CONTEXT = OUTPUT / "context"


def cooccurrence(edges: pl.DataFrame, min_degree: int = 3) -> tuple[list[str], sparse.csr_matrix]:
    """Symmetric counts over nodes touching at least ``min_degree`` transitions.

    A recording seen once or twice has no reliable neighbourhood; keeping it only
    adds noise dimensions to the SVD.
    """
    nodes = sorted(set(edges["mbid_a"]) | set(edges["mbid_b"]))
    index = {m: i for i, m in enumerate(nodes)}
    a = np.fromiter((index[m] for m in edges["mbid_a"]), dtype=np.int64, count=edges.height)
    b = np.fromiter((index[m] for m in edges["mbid_b"]), dtype=np.int64, count=edges.height)
    n = edges["n"].to_numpy().astype(np.float64)
    c = sparse.coo_matrix((n, (a, b)), shape=(len(nodes), len(nodes))).tocsr()
    c = (c + c.T).tocsr()
    degree = np.asarray(c.sum(axis=1)).ravel()
    keep = degree >= min_degree
    c = c[keep][:, keep]
    nodes = [m for m, k in zip(nodes, keep) if k]
    return nodes, c.tocsr()


def ppmi(c: sparse.csr_matrix, alpha: float = 0.75) -> sparse.csr_matrix:
    """Positive PMI with context-distribution smoothing.

    ``alpha=0.75`` (Levy et al.) raises the marginal counts to a power before
    taking the log: without it, hub tracks and one-off rarities dominate the
    space. ``alpha=1`` is plain PPMI.
    """
    total = c.sum()
    row = np.asarray(c.sum(axis=1)).ravel()
    smoothed = row**alpha
    smoothed /= smoothed.sum()
    coo = c.tocoo()
    denom = smoothed[coo.row] * smoothed[coo.col]
    keep = denom > 0
    data = np.log(coo.data[keep] / total) - np.log(denom[keep])
    pos = data > 0
    return sparse.coo_matrix(
        (data[pos], (coo.row[keep][pos], coo.col[keep][pos])), shape=c.shape
    ).tocsr()


def neighbours(nodes: list[str], emb: np.ndarray, k: int = 5) -> None:
    """Print the nearest neighbours of a few familiar tracks, by name."""
    if not TRACKS.exists():
        return
    names: dict[str, str] = {}
    for mbid, artist, title in pl.read_parquet(
        TRACKS, columns=["mbid", "artist", "title"]
    ).iter_rows():
        if mbid and mbid not in names:
            names[mbid] = f"{artist} - {title}"
    probes = [
        "Jeff Buckley",
        "Aphex Twin",
        "Tool",
        "Daft Punk",
        "Nick Drake",
        "Radiohead",
        "Bajofondo",
        "Nu Genea",
    ]
    index = {m: i for i, m in enumerate(nodes)}
    by_name: dict[str, str] = {}
    for mbid, name in names.items():
        if mbid in index:
            by_name.setdefault(name.split(" - ")[0], mbid)
    for probe in probes:
        mbid = by_name.get(probe)
        if mbid is None:
            continue
        i = index[mbid]
        sims = emb @ emb[i]
        top = np.argsort(-sims)[1 : k + 1]
        print(f"  {names[mbid][:40]}")
        for j in top:
            print(f"      {sims[j]:.2f}  {names.get(nodes[j], nodes[j])[:60]}")


def successor_eval(
    nodes: list[str], emb: np.ndarray, rows: int = 2000, keys: int = 256, seed: int = 0
) -> dict:
    """Pooled-256 R@1: can the teacher order the true successor?

    Same protocol as ``eval.py`` so the number is comparable with the content
    model's pooled metric: 255 random catalogue tracks plus the true one, for
    val rows whose context and positive all have teacher embeddings.
    """
    ctx = pl.read_parquet(CONTEXT / "val.parquet", columns=["ctx_ids", "pos_id", "ctx_len"])
    res = pl.read_parquet(RESOLVED, columns=["id", "mbid"])
    id2mb = {i: m for i, m in zip(res["id"], res["mbid"]) if m}
    index = {m: i for i, m in enumerate(nodes)}
    rng = np.random.default_rng(seed)
    ranks = []
    for row in ctx.iter_rows(named=True):
        pos = id2mb.get(row["pos_id"])
        if pos is None or pos not in index:
            continue
        ctxm = [id2mb.get(i) for i in row["ctx_ids"][: row["ctx_len"]]]
        ctxm = [m for m in ctxm if m is not None and m in index]
        if not ctxm:
            continue
        q = emb[[index[m] for m in ctxm]].mean(0)
        q /= max(float(np.linalg.norm(q)), 1e-9)
        cand = rng.integers(0, len(nodes), keys - 1)
        better = (emb[cand] @ q >= emb[index[pos]] @ q).sum()
        ranks.append(1 + int(better))
        if len(ranks) >= rows:
            break
    r = np.array(ranks)
    return {
        "n": len(r),
        "r@1": float((r == 1).mean()),
        "hit@10": float((r <= 10).mean()),
        "hit@32": float((r <= 32).mean()),
        "chance": 1 / keys,
    }


def run(d: int = 128, seed: int = 0, check: bool = True, evaluate: bool = False) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    edges = pl.read_parquet(EDGES)
    nodes, c = cooccurrence(edges)
    print(f"graph: {edges.height:,} pairs, {len(nodes):,} nodes, {c.nnz:,} nnz", flush=True)
    del edges
    p = ppmi(c)
    print(f"ppmi: {p.nnz:,} non-zeros", flush=True)
    del c
    svd = TruncatedSVD(n_components=d, n_iter=7, random_state=seed)
    emb = svd.fit_transform(p).astype(np.float32)
    print(f"svd: d={d}, explained variance {svd.explained_variance_ratio_.sum():.3f}", flush=True)
    del p
    emb /= np.linalg.norm(emb, axis=1, keepdims=True).clip(min=1e-9)
    zero = int((np.linalg.norm(emb, axis=1) == 0).sum())
    np.save(OUT, emb)
    NODES.write_text(json.dumps(nodes))
    print(
        f"wrote {OUT} [{emb.shape[0]:,} x {emb.shape[1]}] and {NODES}"
        f" ({zero:,} degenerate zero rows)",
        flush=True,
    )
    if check:
        neighbours(nodes, emb)
    if evaluate:
        m = successor_eval(nodes, emb)
        print(
            f"successor eval: n={m['n']:,} r@1 {m['r@1']:.4f} "
            f"hit@10 {m['hit@10']:.4f} hit@32 {m['hit@32']:.4f} "
            f"(chance {m['chance']:.4f})",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument(
        "--eval", action="store_true", help="pooled-256 successor retrieval on the val split"
    )
    ap.add_argument(
        "--eval-only", action="store_true", help="skip the fit, evaluate the saved embedding"
    )
    args = ap.parse_args()
    if args.eval_only:
        nodes = json.loads(NODES.read_text())
        emb = np.load(OUT)
        m = successor_eval(nodes, emb)
        print(
            f"successor eval: n={m['n']:,} r@1 {m['r@1']:.4f} "
            f"hit@10 {m['hit@10']:.4f} hit@32 {m['hit@32']:.4f} "
            f"(chance {m['chance']:.4f})",
            flush=True,
        )
        return
    run(args.d, args.seed, check=not args.no_check, evaluate=args.eval)


if __name__ == "__main__":
    main()
