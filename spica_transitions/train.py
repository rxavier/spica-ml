"""Train and evaluate a LightGBM transition ranker.

The task is ranking: for each anchor (a track that aired), the candidates are
other tracks the station played that month in other shows, plus the track that
actually followed. The model scores each candidate; the metrics ask how often
the real next track lands near the top.

`same_artist` / `same_album` are deliberately *not* features: negatives are
different-artist by construction, and Spica excludes same-artist candidates at
inference, so including them would be a shortcut rather than transition quality.

This is the cheap validation baseline. The same parquet can feed a
cross-encoder reranker fine-tune through `anchor_text` / `candidate_text`.
"""

from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

FEATURES = [
    "bpm_delta",
    "bpm_logratio",
    "bpm_abs",
    "camelot_dist",
    "dance_delta",
    "onset_delta",
    "dyn_delta",
    "loudness_delta",
    "year_delta",
    "a_bpm",
    "b_bpm",
    "a_danceability",
    "b_danceability",
    "a_onset_rate",
    "b_onset_rate",
    "a_dyn",
    "b_dyn",
    "a_loudness",
    "b_loudness",
    "energy_delta",
    "energy_abs",
    "a_energy",
    "b_energy",
    "aggressive_delta",
    "happy_delta",
    "sad_delta",
    "relaxed_delta",
    "party_delta",
    "acoustic_delta",
    "electronic_delta",
    "hl_dance_delta",
    "timbre_delta",
    "instrumental_delta",
]

HL_FEATURES = {
    "energy_delta",
    "energy_abs",
    "a_energy",
    "b_energy",
    "aggressive_delta",
    "happy_delta",
    "sad_delta",
    "relaxed_delta",
    "party_delta",
    "acoustic_delta",
    "electronic_delta",
    "hl_dance_delta",
    "timbre_delta",
    "instrumental_delta",
}


def _matrix(frame: pl.DataFrame, features: list[str]) -> np.ndarray:
    return frame.select(
        [pl.col(name).cast(pl.Float64).fill_null(float("nan")) for name in features]
    ).to_numpy()


def _rank_metrics(frame: pl.DataFrame, score: str) -> dict[str, float]:
    ranked = frame.with_columns(
        pl.col(score).rank(method="ordinal", descending=True).over("anchor_id").alias("rank")
    ).filter(pl.col("label") == 1)
    rank = ranked["rank"].to_numpy().astype(float)
    ndcg = np.where(rank <= 5, 1.0 / np.log2(rank + 1.0), 0.0)
    return {
        "groups": frame["anchor_id"].n_unique(),
        "mrr": float((1.0 / rank).mean()),
        "hit@1": float((rank <= 1).mean()),
        "hit@5": float((rank <= 5).mean()),
        "ndcg@5": float(ndcg.mean()),
    }


def _baseline(frame: pl.DataFrame, name: str, expr: pl.Expr) -> dict:
    scored = frame.with_columns(expr.alias("score"))
    metrics = _rank_metrics(scored, "score")
    metrics["model"] = name
    return metrics


def _fit_eval(
    train: pl.DataFrame,
    test: pl.DataFrame,
    features: list[str],
    name: str,
    seed: int,
) -> tuple[dict, lgb.LGBMClassifier]:
    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=seed,
        verbosity=-1,
    )
    model.fit(
        _matrix(train, features),
        train["label"].to_numpy().astype(int),
        feature_name=features,
    )
    scored = test.with_columns(
        pl.Series("score", model.predict_proba(_matrix(test, features))[:, 1])
    )
    metrics = _rank_metrics(scored, "score")
    metrics["model"] = name
    return metrics, model


def run(pairs_path, sample: int | None = None, seed: int = 42) -> None:
    frame = pl.read_parquet(pairs_path)
    if sample:
        frame = frame.sample(n=sample, seed=seed)
    train = frame.filter(pl.col("split") == "train")
    test = frame.filter(pl.col("split") == "test")
    print(
        f"train rows={train.height:,} groups={train['anchor_id'].n_unique():,} "
        f"pos={int(train['label'].sum()):,}"
    )
    print(
        f"test  rows={test.height:,} groups={test['anchor_id'].n_unique():,} "
        f"pos={int(test['label'].sum()):,}"
    )

    results = []
    rng = np.random.default_rng(seed)
    test_rand = test.with_columns(pl.Series("rand", rng.random(test.height)))
    results.append(_baseline(test_rand, "random", pl.col("rand")))
    results.append(_baseline(test, "-bpm_abs", -pl.col("bpm_abs").fill_null(999.0)))
    results.append(_baseline(test, "-camelot", -pl.col("camelot_dist").fill_null(99.0)))
    results.append(
        _baseline(
            test,
            "linear",
            -(
                (pl.col("bpm_abs").fill_null(50.0) / 20.0)
                + (pl.col("camelot_dist").fill_null(6.0) / 2.0)
                + pl.col("dance_delta").abs().fill_null(0.5)
            ),
        )
    )

    variants = [
        ("full", FEATURES),
        ("no-heads", [f for f in FEATURES if f not in HL_FEATURES]),
        ("no-year", [f for f in FEATURES if f != "year_delta"]),
    ]
    models = {}
    for name, features in variants:
        metrics, model = _fit_eval(train, test, features, name, seed)
        results.append(metrics)
        models[name] = model

    table = pl.DataFrame(results).select(
        ["model", "groups", "mrr", "hit@1", "hit@5", "ndcg@5"]
    ).sort("mrr", descending=True)
    print("\n" + table.__str__())

    full = models["full"]
    importance = sorted(
        zip(FEATURES, full.booster_.feature_importance(importance_type="gain")),
        key=lambda pair: -pair[1],
    )
    print("\ntop features (gain, full model):")
    for name, gain in importance[:15]:
        print(f"  {name:16s} {gain:12.0f}")

    out = Path(pairs_path).parent / "ranker.txt"
    full.booster_.save_model(str(out))
    print(f"\nsaved {out}")
