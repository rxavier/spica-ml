"""Fine-tune a cross-encoder reranker on the transition pairs, then export int8 ONNX.

The pair text is short (artist/title/album/year/bpm/key), so max_len 128 is
plenty. Training is full fine-tuning: these are 4-33M parameter models, not a
case for LoRA. The student can later be distilled from a larger teacher.

Usage:
    python -m spica_transitions.finetune \
        --model cross-encoder/ms-marco-MiniLM-L-6-v2 \
        --epochs 3 --batch-size 256 --out models/minilm-l6
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LEN = 128


def _seed(value: int = 42) -> None:
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    torch.cuda.manual_seed_all(value)


def _forward_kwargs(model, ids, mask, types):
    kwargs = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in inspect.signature(model.forward).parameters:
        kwargs["token_type_ids"] = types
    return kwargs


def _load(path: Path) -> pl.DataFrame:
    frame = pl.read_parquet(
        path,
        columns=[
            "anchor_id",
            "anchor_text",
            "candidate_text",
            "label",
            "split",
            "negative_type",
        ],
    )
    frame = frame.filter(
        pl.col("anchor_text").is_not_null() & pl.col("candidate_text").is_not_null()
    )
    # Deterministic 5% of training anchors held out for validation. All rows of
    # an anchor stay together, so the validation groups are intact.
    train = frame.filter(pl.col("split") == "train")
    is_val = pl.col("anchor_id").hash(seed=17) % 20 == 0
    parts = [
        train.filter(~is_val).with_columns(pl.lit("train").alias("part")),
        train.filter(is_val).with_columns(pl.lit("val").alias("part")),
        frame.filter(pl.col("split") == "test").with_columns(pl.lit("test").alias("part")),
    ]
    for part in parts:
        name = part["part"][0]
        print(
            f"{name}: rows={part.height:,} anchors={part['anchor_id'].n_unique():,} "
            f"pos={int(part['label'].sum()):,}"
        )
    return pl.concat(parts)


def _tokenize(frame: pl.DataFrame, tokenizer, max_len: int) -> dict:
    ids, mask, types = [], [], []
    anchors = frame["anchor_id"].cast(pl.Categorical).to_physical().to_numpy()
    for start in range(0, frame.height, 20_000):
        chunk = frame.slice(start, 20_000)
        enc = tokenizer(
            chunk["anchor_text"].to_list(),
            chunk["candidate_text"].to_list(),
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="np",
        )
        ids.append(enc["input_ids"].astype(np.int64))
        mask.append(enc["attention_mask"].astype(np.int64))
        types.append(
            enc.get("token_type_ids", np.zeros_like(enc["input_ids"])).astype(np.int64)
        )
        print(f"  tokenized {min(start + 20_000, frame.height):,}/{frame.height:,}", end="\r")
    print()
    return {
        "input_ids": torch.from_numpy(np.concatenate(ids)),
        "attention_mask": torch.from_numpy(np.concatenate(mask)),
        "token_type_ids": torch.from_numpy(np.concatenate(types)),
        "labels": torch.from_numpy(frame["label"].to_numpy().astype(np.float32)),
        "anchors": torch.from_numpy(anchors),
    }


def _dataset(tensors: dict) -> TensorDataset:
    return TensorDataset(
        tensors["input_ids"],
        tensors["attention_mask"],
        tensors["token_type_ids"],
        tensors["labels"],
        tensors["anchors"],
    )


@torch.no_grad()
def _predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    scores, labels, anchors = [], [], []
    for ids, mask, types, label, anchor in tqdm(loader, desc="eval", leave=False):
        ids = ids.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        types = types.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(**_forward_kwargs(model, ids, mask, types)).logits
        scores.append(logits.squeeze(-1).float().cpu().numpy())
        labels.append(label.numpy())
        anchors.append(anchor.numpy())
    return np.concatenate(scores), np.concatenate(labels), np.concatenate(anchors)


def _metrics(scores, labels, anchors) -> dict:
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


def _export_onnx(model, tokenizer, out_dir: Path) -> None:
    model_dir = out_dir / "model"
    model.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)

    onnx_dir = out_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification

        ort_model = ORTModelForSequenceClassification.from_pretrained(
            model_dir, export=True
        )
        ort_model.save_pretrained(onnx_dir)
    except Exception as exc:
        print("optimum export failed, falling back to torch.onnx:", exc)
        model.cpu().eval()
        dummy = tokenizer(
            "a track",
            "another track",
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        inputs = [dummy["input_ids"], dummy["attention_mask"]]
        input_names = ["input_ids", "attention_mask"]
        dynamic_axes = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        }
        if "token_type_ids" in inspect.signature(model.forward).parameters:
            inputs.append(dummy["token_type_ids"])
            input_names.append("token_type_ids")
            dynamic_axes["token_type_ids"] = {0: "batch", 1: "seq"}
        torch.onnx.export(
            model,
            tuple(inputs),
            onnx_dir / "model.onnx",
            input_names=input_names,
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
        )
    tokenizer.save_pretrained(onnx_dir)

    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        onnx_dir / "model.onnx",
        onnx_dir / "model_quantized.onnx",
        weight_type=QuantType.QInt8,
    )
    print(f"wrote {onnx_dir / 'model_quantized.onnx'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--pairs", default="data/pairs.parquet")
    parser.add_argument("--out", default="models/reranker")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup", type=float, default=0.06)
    parser.add_argument("--max-anchors", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = _load(Path(args.pairs))
    if args.max_anchors:
        keep = frame["anchor_id"].unique().sample(args.max_anchors, seed=args.seed)
        frame = frame.filter(pl.col("anchor_id").is_in(keep))
    n_train = int((frame["part"] == "train").sum())
    n_val = int((frame["part"] == "val").sum())
    n_test = int((frame["part"] == "test").sum())
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    print("tokenizing ...")
    tensors = _tokenize(frame, tokenizer, MAX_LEN)
    del frame
    cut1, cut2 = n_train, n_train + n_val
    train_ds = _dataset({k: v[:cut1] for k, v in tensors.items()})
    val_ds = _dataset({k: v[cut1:cut2] for k, v in tensors.items()})
    test_ds = _dataset({k: v[cut2:] for k, v in tensors.items()})

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.eval_batch_size, pin_memory=True)

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(train_loader) * args.epochs
    warmup = int(steps * args.warmup)

    def schedule(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        return max(0.0, (steps - step) / max(1, steps - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    criterion = torch.nn.BCEWithLogitsLoss()
    best = -1.0
    history = []
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        started = time.time()
        for ids, mask, types, labels, _anchors in tqdm(train_loader, desc=f"epoch {epoch}"):
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            types = types.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**_forward_kwargs(model, ids, mask, types)).logits.squeeze(-1)
                loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item() * labels.numel()
            step += 1
        train_loss = total / len(train_ds)
        scores, labels, anchors = _predict(model, val_loader, device)
        metrics = _metrics(scores, labels, anchors)
        metrics.update({"epoch": epoch, "train_loss": train_loss, "seconds": round(time.time() - started, 1)})
        history.append(metrics)
        print(metrics)
        if metrics["mrr"] > best:
            best = metrics["mrr"]
            model.save_pretrained(out_dir / "best")
            tokenizer.save_pretrained(out_dir / "best")

    print("\nloading best checkpoint and evaluating on 2022 test ...")
    model = AutoModelForSequenceClassification.from_pretrained(out_dir / "best").to(device)
    scores, labels, anchors = _predict(model, test_loader, device)
    test_metrics = _metrics(scores, labels, anchors)
    print("test:", test_metrics)
    (out_dir / "metrics.json").write_text(
        json.dumps({"history": history, "test": test_metrics, "model": args.model}, indent=2)
    )

    _export_onnx(model, tokenizer, out_dir)
    print("done")


if __name__ == "__main__":
    main()
