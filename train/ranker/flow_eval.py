"""Flow evaluation: judge picks by the coherence of the transition, not by R@1.

The product does not ask "was this the track that aired next?" - it asks "is this
a good next track?". A station ranks its whole library, takes a diverse top-k and
samples it; what matters is that consecutive airings do not clash. Exact-match
R@1 cannot see that, and the pooled metric in ``eval.py`` is blind to it too.

This replays the recorded ledger instead of re-scoring: every aired play in
``history/<station>.jsonl`` is matched to the pick entry that produced it in
``history/<station>.picks.jsonl`` (by track id, the latest pick at or before the
air time), and the transition from the audible predecessor is measured with the
tagger attributes from ``analysis.db``.

Per-axis deltas are reported per pick class (ranker / llm / random), because the
old LLM DJ and the ranker behave very differently and averaging them hides that.
The guard-override column is ``ceiling - score``: how much the heuristic
penalties moved the pick off the ranker's raw favourite.

The blind export writes the worst and a random sample of transitions as JSON so
they can be listened to without labels - the only ground truth that matters.

    python -m train.ranker.flow_eval --station all --station alt
    python -m train.ranker.flow_eval --station alt --blind 20
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

STATE = Path(os.environ.get("SPICA_STATE", "~/spica/state")).expanduser()
# The tagger's target order in analysis.db:track_tags (spica/queries/tags.py).
TARGETS = (
    "valence",
    "energy",
    "danceability",
    "instrumentalness",
    "acousticness",
    "speechiness",
    "liveness",
    "tempo",
    "loudness",
)
# Axes compared on the same 0-1 scale; tempo and loudness are not.
UNIT = (
    "valence",
    "energy",
    "danceability",
    "instrumentalness",
    "acousticness",
    "speechiness",
    "liveness",
)
# The sharp-jump threshold the production guard treats as audible (it penalises
# anything past a 0.15 deadband; 0.4 is where a jump is plainly audible).
SHARP = 0.4


def load_tags(path: Path) -> dict[str, np.ndarray]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    cols = ",".join(TARGETS)
    out = {
        r[0]: np.array(r[1:], dtype=np.float64)
        for r in con.execute(f"SELECT track_id,{cols} FROM track_tags")
    }
    con.close()
    return out


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def classify(pick: dict) -> str:
    """ranker / llm / random, from the pick entry's reason (never from the date)."""
    reason = pick.get("reason") or ""
    if reason == "Ranker":
        return "ranker"
    if reason == "Random":
        return "random"
    return "llm"


def match(plays: list[dict], picks: list[dict]) -> list[dict]:
    """Pair each aired pick with the pick entry that produced it.

    A track can be picked and then sit in the queue for a while, so the right
    entry is the latest pick of that id at or before the air time - not any pick
    of the id, and not the air time of the entry.
    """
    by_id: dict[str, list[dict]] = defaultdict(list)
    for p in picks:
        by_id[str(p.get("id"))].append(p)
    for v in by_id.values():
        v.sort(key=lambda p: p["t"])
    out = []
    for prev, cur in zip(plays, plays[1:]):
        if cur.get("source") not in {"llm", "dj", "pool"}:
            continue  # standby / fallback rotation: not a deliberate pick
        entry = None
        for p in by_id.get(str(cur.get("id")), ()):
            if p["t"] <= cur["t"]:
                entry = p
        if entry is None:
            continue
        out.append({"prev": prev, "cur": cur, "pick": entry, "class": classify(entry)})
    return out


def summarize(
    matched: list[dict], tags: dict[str, np.ndarray], k: int = 0
) -> tuple[dict, list[dict]]:
    ix = {name: i for i, name in enumerate(TARGETS)}
    unit_ix = [ix[a] for a in UNIT]
    rows: list[dict] = []
    for m in matched:
        a, b = tags.get(m["prev"]["id"]), tags.get(m["cur"]["id"])
        if a is None or b is None:
            continue
        d = np.abs(b - a)
        ev = max(d[ix["energy"]], d[ix["valence"]])
        entry = {
            "class": m["class"],
            "max_ev": float(ev),
            "axes": d.tolist(),
            "sharp": bool(ev > SHARP),
            "sharp_any": bool(max(d[unit_ix]) > SHARP),
            "t": m["cur"]["t"],
            "prev": f"{m['prev'].get('artist')} - {m['prev'].get('title')}",
            "pick": f"{m['cur'].get('artist')} - {m['cur'].get('title')}",
        }
        if (
            m["class"] == "ranker"
            and m["pick"].get("score") is not None
            and m["pick"].get("ceiling") is not None
        ):
            entry["override"] = float(m["pick"]["ceiling"] - m["pick"]["score"])
        rows.append(entry)

    flag_score(rows)
    pooled = np.array([r["flag"] for r in rows])
    per: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        per[r["class"]].append(r)
    out = {}
    for cls, rs in per.items():
        ev = np.array([r["max_ev"] for r in rs])
        axes = np.array([r["axes"] for r in rs])
        flag = np.array([r["flag"] for r in rs])
        # Percentile of each pick inside the whole ledger, not a hard threshold:
        # the score has no absolute unit, it only orders transitions.
        pct = (pooled[None, :] <= flag[:, None]).mean(1)
        d = {
            "n": len(rs),
            "max_ev_mean": float(ev.mean()),
            "max_ev_p90": float(np.percentile(ev, 90)),
            "sharp_rate": float(np.mean(ev > SHARP)),
            "sharp_any_rate": float(np.mean([r["sharp_any"] for r in rs])),
            "flag_mean": float(flag.mean()),
            "flag_pct_mean": float(pct.mean()),
            "flag_pct_p90": float(np.percentile(pct, 90)),
            "axes_mean": {name: float(axes[:, i].mean()) for i, name in enumerate(TARGETS)},
        }
        if "override" in rs[0]:
            ov = np.array([r["override"] for r in rs])
            d |= {"override_mean": float(ov.mean()), "override_frac_gt05": float(np.mean(ov > 0.5))}
        out[cls] = d
    top = (
        sorted((r for r in rows if r["class"] == "ranker"), key=lambda r: -r["flag"])[:k]
        if k
        else []
    )
    return out, top


# How much an axis counts when judging a clash. Set from the user's verdicts on
# spot-checked transitions (work/flow/verdicts.tsv): valence caught a real clash,
# instrumentalness is real but not monotone with magnitude, while liveness and
# acousticness flags were judged fine - they say nothing useful and are zeroed.
AXIS_WEIGHT = {
    "valence": 1.0,
    "energy": 1.0,
    "acousticness": 0.0,
    "danceability": 0.5,
    "instrumentalness": 0.7,
    "speechiness": 0.3,
    "liveness": 0.0,
    "tempo": 0.2,
    "loudness": 0.3,
}


def flag_score(rows: list[dict]) -> None:
    """Robust multi-axis anomaly score per transition, in place.

    Each axis delta is standardised by its own median/MAD over the whole
    ledger, so an axis that always moves (tempo) does not dominate one that
    rarely does (valence). Only jumps *away* from the median count: z is
    clipped at zero before weighting. The score is the weighted RMS of those
    z values - roughly "how many robust sds out on several axes at once".

    The ledger contains three known populations - the ranker, the old LLM DJ
    and random fallbacks - so the LLM and random classes calibrate what a
    flagged pick looks like without anyone listening.
    """
    m = np.array([r["axes"] for r in rows])
    med = np.median(m, axis=0)
    mad = 1.4826 * np.median(np.abs(m - med), axis=0)
    mad[mad < 1e-6] = 1.0
    w = np.array([AXIS_WEIGHT[a] for a in TARGETS])
    # Clip: past 5 robust sds an axis is "very far", and without the cap a
    # bimodal axis with a tiny MAD (acousticness) swamps everything else.
    z = np.clip((m - med) / mad, 0.0, 5.0)
    score = np.sqrt((z**2 * w).sum(1) / w.sum())
    top = np.argmax(z * np.sqrt(w), axis=1)
    for r, s, t, zz in zip(rows, score, top, z):
        r["flag"] = float(s)
        r["flag_axis"] = TARGETS[int(t)]
        r["flag_z"] = {a: float(v) for a, v in zip(TARGETS, zz) if v > 1.5}


def blind_export(
    matched: list[dict], tags: dict[str, np.ndarray], k: int, station: str, out_dir: Path
) -> Path:
    """Worst-k and random-k transitions, unlabelled, for listening."""
    ix = {name: i for i, name in enumerate(TARGETS)}
    rows = []
    for m in matched:
        a, b = tags.get(m["prev"]["id"]), tags.get(m["cur"]["id"])
        if a is None or b is None:
            continue
        d = np.abs(b - a)
        rows.append(
            {
                "station": station,
                "class": m["class"],
                "t": m["cur"]["t"],
                "max_ev": float(max(d[ix["energy"]], d[ix["valence"]])),
                "prev": {"artist": m["prev"].get("artist"), "title": m["prev"].get("title")},
                "pick": {"artist": m["cur"].get("artist"), "title": m["cur"].get("title")},
            }
        )
    rows.sort(key=lambda r: -r["max_ev"])
    worst, rest = rows[:k], rows
    rng = random.Random(0)
    sample = rng.sample(rest, min(k, len(rest)))
    items = [{"group": "worst", **{k2: v for k2, v in r.items() if k2 != "max_ev"}} for r in worst]
    items += [
        {"group": "random", **{k2: v for k2, v in r.items() if k2 != "max_ev"}} for r in sample
    ]
    rng.shuffle(items)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"blind_{station}.json"
    path.write_text(json.dumps(items, indent=1))
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--station", action="append", help="station id, repeatable (default: all and alt)"
    )
    ap.add_argument("--history", default=str(STATE / "history"))
    ap.add_argument("--analysis", default=str(STATE / "analysis.db"))
    ap.add_argument(
        "--blind",
        type=int,
        default=0,
        help="also export this many worst + random transitions per station",
    )
    ap.add_argument(
        "--flag", type=int, default=0, help="list this many most anomalous ranker picks per station"
    )
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tags = load_tags(Path(args.analysis))
    stations = args.station or ["all", "alt"]
    report = {}
    for station in stations:
        plays = read_jsonl(Path(args.history) / f"{station}.jsonl")
        picks = read_jsonl(Path(args.history) / f"{station}.picks.jsonl")
        matched = match(plays, picks)
        summary, flagged = summarize(matched, tags, k=args.flag)
        report[station] = summary
        print(f"\n== {station}  ({len(matched):,} matched airings)")
        print(
            f"{'class':8s} {'n':>5s} {'maxEV':>6s} {'p90':>5s} "
            f"{f'sharp>{SHARP:.1f}':>8s} {'any-axis':>8s} {'flag':>5s} "
            f"{'pct':>5s} {'p90':>5s} {'override':>8s}"
        )
        for cls, d in sorted(summary.items()):
            print(
                f"{cls:8s} {d['n']:5d} {d['max_ev_mean']:6.3f} "
                f"{d['max_ev_p90']:5.3f} {d['sharp_rate']:8.3f} "
                f"{d['sharp_any_rate']:8.3f} {d['flag_mean']:5.2f} "
                f"{d['flag_pct_mean']:5.2f} {d['flag_pct_p90']:5.2f} "
                f"{d.get('override_mean', float('nan')):8.2f}"
            )
        for r in flagged:
            axis = ", ".join(
                f"{a} z={v:.1f}" for a, v in sorted(r["flag_z"].items(), key=lambda x: -x[1])[:3]
            )
            print(
                f"  flag {r['flag']:.1f} [{r['flag_axis']}] {r['t']}  "
                f"{r['prev']}  ->  {r['pick']}   ({axis})"
            )
        if args.blind:
            print(
                f"  blind sample -> {blind_export(matched, tags, args.blind, station, Path('work/flow'))}"
            )
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
