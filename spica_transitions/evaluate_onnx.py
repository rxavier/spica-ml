"""Evaluate a fine-tuned int8 ONNX reranker on the 2022 test split.

This is the CPU-side check: ranking quality and the real per-set latency of the
artifact that would ship, not a PyTorch number.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import onnxruntime as ort
import polars as pl
from transformers import AutoTokenizer


def metrics(scores, labels, anchors) -> dict:
    frame = pl.DataFrame(
        {
            "anchor": anchors.astype(np.int64),
            "score": scores.astype(np.float64),
            "label": labels.astype(np.int8),
        }
    )
    ranked = frame.with_columns(
        pl.col("score").rank(method="ordinal", descending=True).over("anchor").alias("rank")
    ).filter(pl.col("label") == 1)
    rank = ranked["rank"].to_numpy().astype(float)
    ndcg = np.where(rank <= 5, 1.0 / np.log2(rank + 1.0), 0.0)
    return {
        "groups": int(frame["anchor"].n_unique()),
        "mrr": float((1.0 / rank).mean()),
        "hit@1": float((rank <= 1).mean()),
        "hit@5": float((rank <= 5).mean()),
        "ndcg@5": float(ndcg.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="dir with model_quantized.onnx + tokenizer")
    parser.add_argument("--pairs", default="data/pairs.parquet")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-anchors", type=int, default=None)
    args = parser.parse_args()

    frame = pl.read_parquet(
        args.pairs, columns=["anchor_id", "anchor_text", "candidate_text", "label", "split"]
    ).filter(pl.col("split") == "test")
    if args.max_anchors:
        # Keep complete groups: sampling rows would shrink the candidate set.
        keep = frame["anchor_id"].unique().sample(args.max_anchors, seed=42)
        frame = frame.filter(pl.col("anchor_id").is_in(keep))
    anchors = frame["anchor_id"].cast(pl.Categorical).to_physical().to_numpy()
    labels = frame["label"].to_numpy().astype(np.float32)
    texts_a = frame["anchor_text"].to_list()
    texts_b = frame["candidate_text"].to_list()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        f"{args.model}/model_quantized.onnx",
        options,
        providers=["CPUExecutionProvider"],
    )
    names = [item.name for item in session.get_inputs()]

    scores = []
    started = time.perf_counter()
    for start in range(0, len(texts_a), args.batch_size):
        end = min(start + args.batch_size, len(texts_a))
        enc = tokenizer(
            texts_a[start:end],
            texts_b[start:end],
            padding="max_length",
            truncation=True,
            max_length=args.max_len,
            return_tensors="np",
        )
        feed = {
            key: enc[key].astype(np.int64)
            for key in ("input_ids", "attention_mask", "token_type_ids")
            if key in names and key in enc
        }
        logits = session.run(None, feed)[0]
        scores.append(logits.reshape(-1))
    scores = np.concatenate(scores)
    elapsed = time.perf_counter() - started

    result = metrics(scores, labels, anchors)
    result["rows"] = len(labels)
    result["seconds"] = round(elapsed, 2)
    print(pl.DataFrame([result]))

    # Latency for one set: 32 candidates, batch 32.
    sample_a = texts_a[:32]
    sample_b = texts_b[:32]
    enc = tokenizer(
        sample_a,
        sample_b,
        padding="max_length",
        truncation=True,
        max_length=args.max_len,
        return_tensors="np",
    )
    feed = {
        key: enc[key].astype(np.int64)
        for key in ("input_ids", "attention_mask", "token_type_ids")
        if key in names and key in enc
    }
    session.run(None, feed)
    times = []
    for _ in range(10):
        t = time.perf_counter()
        session.run(None, feed)
        times.append(time.perf_counter() - t)
    print(f"batch-32 forward: {np.median(times) * 1000:.1f} ms")


if __name__ == "__main__":
    main()
