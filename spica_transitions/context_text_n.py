"""Variable-N text context cross-encoder on the final transitions dataset.

Builds tokenized pair arrays for N=1..6 from data/final/context, then fine-tunes
TinyBERT-L2 with context-length cycling and negative resampling. Candidate first,
then the last N context tracks. Evaluation slices N=1/3/6.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
CONTEXT = ROOT / "data" / "final" / "context"
TRACKS = ROOT / "data" / "final" / "tracks.parquet"
TEXT_EXTRA = ROOT / "data" / "final" / "text_n3"
TEXT_BASE = ROOT / "data" / "final" / "text_base"
MODEL_DIR = ROOT / "models" / "context"
MAXLEN = 512
TRACK_MAX = 71


def artist_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def metadata() -> dict[str, tuple[str, str, str, str]]:
    frame = pl.read_parquet(TRACKS, columns=["id", "artist", "title", "album", "year", "key", "key_scale"])
    out = {}
    for row in frame.iter_rows(named=True):
        year = str(row["year"]) if row["year"] is not None else ""
        out[row["id"]] = (row["artist"] or "", row["title"] or "", row["album"] or "", year,
                          row["key"] or "", row["key_scale"] or "")
    return out


def features(rows) -> dict[str, list[float]]:
    out = {}
    for row in rows:
        for tid, feat in zip(row["ctx_ids"], row["ctx"]):
            out.setdefault(tid, feat)
        out.setdefault(row["pos_id"], row["pos"])
        for tid, feat in zip(row["neg_ids"], row["negs"]):
            out.setdefault(tid, feat)
    return out


def text(meta, feat, tid: str, extra: bool = True) -> str:
    artist, title, album, year, key, scale = meta.get(tid, ("", "", "", "", "", ""))
    bits = []
    if feat is not None:
        line = f"bpm: {feat[0] * 200.0:.0f} | key: {key} {scale} | energy: {feat[4]:.2f}"
        if extra:
            line += (f" | happy: {feat[6]:.2f} | sad: {feat[7]:.2f}"
                     f" | electronic: {feat[11]:.2f} | timbre: {feat[13]:.2f}"
                     f" | instrumental: {feat[14]:.2f}")
        bits.append(line)
    bits.append(f"{artist or tid} — {title or ''}")
    if album:
        bits.append(f"[{album}]")
    if year:
        bits.append(f"({year})")
    return " ".join(bits)


def build(model_name: str, extra: bool = True) -> None:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    meta = metadata()
    root_all = TEXT_EXTRA if extra else TEXT_BASE
    for split in ("train", "val", "test"):
        frame = pl.read_parquet(CONTEXT / f"{split}.parquet")
        rows = frame.to_dicts()
        if not rows:
            continue
        feats = features(rows)
        track_ids = {
            tid: tokenizer(text(meta, feats.get(tid), tid, extra), add_special_tokens=False,
                           truncation=True, max_length=TRACK_MAX)["input_ids"]
            for tid in feats
        }
        per = 1 + len(rows[0]["neg_ids"])
        root = root_all / split
        root.mkdir(parents=True, exist_ok=True)
        (root / "meta.json").write_text(json.dumps({
            "groups": len(rows), "k": per - 1,
            "domains": [r["source"] for r in rows],
        }))
        sep = tokenizer.sep_token_id
        cls = tokenizer.cls_token_id
        pad = tokenizer.pad_token_id or 0
        for n in range(1, 7):
            total = len(rows) * per
            ids = np.full((total, MAXLEN), pad, np.int16)
            mask = np.zeros((total, MAXLEN), np.int16)
            types = np.zeros((total, MAXLEN), np.int16)
            labels = np.zeros(total, np.int8)
            for g, row in enumerate(rows):
                ctx_ids = row["ctx_ids"][-n:]
                ctx_seq = []
                for tid in ctx_ids:
                    ctx_seq += track_ids.get(tid, []) + [sep]
                for j, cand in enumerate([row["pos_id"]] + row["neg_ids"]):
                    cand_ids = track_ids.get(cand, [])[:TRACK_MAX]
                    room = max(0, MAXLEN - len(cand_ids) - 3)
                    ctx_part = ctx_seq[:room]
                    seq = [cls] + cand_ids + [sep] + ctx_part + [sep]
                    seq = seq[:MAXLEN]
                    at = g * per + j
                    ids[at, :len(seq)] = seq
                    mask[at, :len(seq)] = 1
                    types[at, :len(seq)] = [0] * (len(cand_ids) + 2) + [1] * (len(ctx_part) + 1)
                    labels[at] = 1 if j == 0 else 0
            out = root / f"n{n}"
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "input_ids.npy", ids)
            np.save(out / "attention_mask.npy", mask)
            np.save(out / "token_type_ids.npy", types)
            np.save(out / "labels.npy", labels)
            print(f"{split} n={n}: {len(rows):,} groups / {total:,} pairs", flush=True)


def load(split: str, n: int, extra: bool = True):
    root = (TEXT_EXTRA if extra else TEXT_BASE) / split
    meta = json.loads((root / "meta.json").read_text())
    d = root / f"n{n}"
    return (np.load(d / "input_ids.npy", mmap_mode="r"),
            np.load(d / "attention_mask.npy", mmap_mode="r"),
            np.load(d / "token_type_ids.npy", mmap_mode="r"),
            np.load(d / "labels.npy"), meta)


class Pairs:
    def __init__(self, ids, mask, types, labels):
        self.ids, self.mask, self.types, self.labels = ids, mask, types, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        import torch
        return (torch.from_numpy(self.ids[i].astype(np.int64)),
                torch.from_numpy(self.mask[i].astype(np.int64)),
                torch.from_numpy(self.types[i].astype(np.int64)),
                torch.tensor(float(self.labels[i])))


class MixedPairs:
    """Per-example context length: each sample is (n, pair_index)."""
    def __init__(self, arrays, samples):
        self.arrays = arrays
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        import torch
        n, at = self.samples[i]
        ids, mask, types, labels = self.arrays[n]
        return (torch.from_numpy(ids[at].astype(np.int64)),
                torch.from_numpy(mask[at].astype(np.int64)),
                torch.from_numpy(types[at].astype(np.int64)),
                torch.tensor(float(labels[at])))


def metrics(ranks):
    ranks = np.asarray(ranks, float)
    ndcg = np.where(ranks <= 5, 1.0 / np.log2(ranks + 1), 0.0)
    return {"n": len(ranks), "mrr": float((1 / ranks).mean()),
            "hit@1": float((ranks <= 1).mean()), "hit@5": float((ranks <= 5).mean()),
            "ndcg@5": float(ndcg.mean())}


def score(model, loader, device):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for ids, mask, types, _label in loader:
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            types = types.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=ids, attention_mask=mask, token_type_ids=types).logits
            out.append(logits.squeeze(-1).float().cpu().numpy())
    return np.concatenate(out)


def evaluate(model, split, n, device, batch=512, extra=True):
    from torch.utils.data import DataLoader
    ids, mask, types, labels, meta = load(split, n, extra)
    loader = DataLoader(Pairs(ids, mask, types, labels), batch_size=batch)
    scores = score(model, loader, device).reshape(-1, 1 + meta["k"])
    ranks = (scores > scores[:, :1]).sum(1) + 1
    domains = np.asarray(meta["domains"])
    result = {"all": metrics(ranks), "non_mb": metrics(ranks[domains != "mb"])}
    for d in sorted(set(domains)):
        result[d] = metrics(ranks[domains == d])
    return result


def train(model_name: str, epochs: int, neg_sample: int, batch: int, lr: float,
          exclude_mb: bool, fixed_n: int | None = None, mixed: bool = False,
          extra: bool = True, warmup: float = 0.06, patience: int = 3) -> None:
    import random
    import torch
    from torch.utils.data import DataLoader, Subset
    from transformers import AutoModelForSequenceClassification

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = (("mixed-n" if mixed else ("fixed-n" + str(fixed_n) if fixed_n else "variable-n"))
           + "-" + model_name.split("/")[-1] + ("-no-mb" if exclude_mb else "")
           + ("-eplus" if extra else "-base") + f"-lr{lr:g}")
    out = MODEL_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    best = -1.0
    bad_epochs = 0
    scheduler = None
    from transformers import AutoTokenizer
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    mixed_arrays = None
    if mixed:
        mixed_arrays = {n: load("train", n, extra)[:4] for n in range(1, 7)}
        meta = load("train", 1, extra)[4]
        groups = np.arange(meta["groups"])
        if exclude_mb:
            domains = np.asarray(meta["domains"])
            groups = groups[domains != "mb"]
        per = 1 + meta["k"]
    for epoch in range(1, epochs + 1):
        if mixed:
            samples = []
            for g in groups:
                n = int(rng.integers(1, 7))
                samples.append((n, int(g * per)))
                negs = rng.choice(np.arange(1, per), neg_sample, replace=False)
                samples.extend((n, int(g * per + j)) for j in negs)
            rng.shuffle(samples)
            ds = MixedPairs(mixed_arrays, samples)
            loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=4, pin_memory=True)
            n = 0
        else:
            n = fixed_n if fixed_n else (epoch - 1) % 6 + 1
            ids, mask, types, labels, meta = load("train", n, extra)
            groups = np.arange(meta["groups"])
            if exclude_mb:
                domains = np.asarray(meta["domains"])
                groups = groups[domains != "mb"]
            per = 1 + meta["k"]
            idx = []
            for g in groups:
                idx.append(g * per)
                negs = rng.choice(np.arange(1, per), neg_sample, replace=False)
                idx.extend(g * per + negs)
            idx = np.asarray(idx)
            rng.shuffle(idx)
            ds = Subset(Pairs(ids, mask, types, labels), idx.tolist())
            loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=4, pin_memory=True)
        if scheduler is None and warmup > 0:
            total_steps = len(loader) * epochs
            warmup_steps = max(1, int(total_steps * warmup))

            def lr_lambda(step: int) -> float:
                if step < warmup_steps:
                    return step / warmup_steps
                return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
            print(f"steps: {total_steps} warmup: {warmup_steps} "
                  f"patience: {patience}", flush=True)
        model.train()
        total = 0.0
        from tqdm import tqdm
        desc = f"epoch {epoch} n={'mix' if mixed else n}"
        for ids_b, mask_b, types_b, labels_b in tqdm(loader, desc=desc):
            ids_b = ids_b.to(device, non_blocking=True)
            mask_b = mask_b.to(device, non_blocking=True)
            types_b = types_b.to(device, non_blocking=True)
            labels_b = labels_b.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=ids_b, attention_mask=mask_b, token_type_ids=types_b).logits.squeeze(-1)
                loss = loss_fn(logits, labels_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if scheduler is not None:
                scheduler.step()
            total += float(loss) * len(labels_b)
        values = [evaluate(model, "val", k, device, extra=extra)["non_mb"]["mrr"] for k in (1, 3, 6)]
        mean = float(np.mean(values))
        print(f"epoch {epoch} n={'mix' if mixed else n}: loss {total/len(ds):.4f} val non-MB MRR "
              f"{values[0]:.4f}/{values[1]:.4f}/{values[2]:.4f} mean {mean:.4f}", flush=True)
        if mean > best + 1e-5:
            best = mean
            bad_epochs = 0
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
        elif patience > 0:
            bad_epochs += 1
            print(f"no improvement ({bad_epochs}/{patience})", flush=True)
            if bad_epochs >= patience:
                print("early stop", flush=True)
                break
    model = AutoModelForSequenceClassification.from_pretrained(out).to(device)
    results = {"best_val_mean_mrr": best, "test": {}}
    for k in (1, 3, 6):
        results["test"][str(k)] = evaluate(model, "test", k, device, extra=extra)
        print(f"TEST n={k}: {results['test'][str(k)]['all']} non_mb={results['test'][str(k)]['non_mb']}", flush=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print("wrote", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("build", "train"))
    p.add_argument("--model", default="cross-encoder/ms-marco-TinyBERT-L-2-v2")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--neg-sample", type=int, default=8)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--exclude-mb", action="store_true")
    p.add_argument("--fixed-n", type=int, default=None)
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--schema", choices=("base", "extra"), default="extra")
    p.add_argument("--warmup", type=float, default=0.06)
    p.add_argument("--patience", type=int, default=3)
    args = p.parse_args()
    extra = args.schema == "extra"
    if args.command == "build":
        build(args.model, extra)
    else:
        train(args.model, args.epochs, args.neg_sample, args.batch, args.lr,
              args.exclude_mb, args.fixed_n, args.mixed, extra,
              args.warmup, args.patience)


if __name__ == "__main__":
    main()
