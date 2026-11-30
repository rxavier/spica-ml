"""Context cross-encoder: pretrained text model over (candidate, last N tracks).

Builds tokenized pairs from data/context groups (1 positive + K negatives per
group), with the candidate first and the context tracks after it, then fine-tunes
TinyBERT-L2 or MiniLM-L6. Same train/val/test split as the numeric context MLP.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import polars as pl

from . import config

OUT = config.ROOT / "data" / "context"
TEXT = OUT / "text"
MODEL_DIR = config.ROOT / "models" / "context"
MAXLEN = 256
CAND_MAX = 64


def _artist_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


def _metadata() -> dict[str, tuple[str, str, str, str]]:
    out = {}
    kexp = sqlite3.connect(f"file:{config.DB}?mode=ro", uri=True)
    for rid, artist, title, album, release in kexp.execute(
        "SELECT recording_id, artist, song AS title, album, release_date FROM plays"
        " WHERE recording_id IS NOT NULL AND recording_id != ''"
    ):
        if rid not in out:
            year = (release or "")[:4]
            out[rid] = (artist or "", title or "", album or "", year)
    corpus = sqlite3.connect(f"file:{config.DATA / 'corpus.sqlite'}?mode=ro", uri=True)
    for mbid, artist, title, album in corpus.execute(
        "SELECT mbid, artist, title, album FROM playlist_tracks"
        " WHERE mbid IS NOT NULL AND mbid != ''"
    ):
        if mbid not in out:
            out[mbid] = (artist or "", title or "", album or "", "")
    return out


def _features(groups: list[pl.DataFrame]) -> dict[str, list[float]]:
    out = {}
    for frame in groups:
        for row in frame.iter_rows(named=True):
            for tid, feat in zip(row["ctx_ids"], row["ctx"]):
                out.setdefault(tid, feat)
            out.setdefault(row["pos_id"], row["pos"])
            for tid, feat in zip(row["neg_ids"], row["negs"]):
                out.setdefault(tid, feat)
    return out


def _text(meta, feat, tid: str) -> str:
    artist, title, album, year = meta.get(tid, ("", "", "", ""))
    bits = [f"{artist or tid} — {title or ''}"]
    if album:
        bits.append(f"[{album}]")
    if year:
        bits.append(f"({year})")
    if feat is not None:
        bpm = feat[0] * 200.0
        energy = feat[4]
        bits.append(f"· {bpm:.0f} bpm · energy {energy:.2f}")
    return " ".join(bits)


def _build_split(split: str, tokenizer, meta, feats, track_ids: dict[str, list[int]]) -> None:
    frame = pl.read_parquet(OUT / f"{split}.parquet")
    if not frame.height:
        return
    rows = frame.to_dicts()
    k = len(rows[0]["neg_ids"])
    per = 1 + k
    total = len(rows) * per
    ids = np.full((total, MAXLEN), tokenizer.pad_token_id or 0, np.int16)
    mask = np.zeros((total, MAXLEN), np.int16)
    types = np.zeros((total, MAXLEN), np.int16)
    labels = np.zeros(total, np.int8)
    group_domains = [r["domain"] for r in rows]
    sep = tokenizer.sep_token_id
    cls = tokenizer.cls_token_id
    for g, row in enumerate(rows):
        ctx_seq = []
        for tid in row["ctx_ids"]:
            ctx_seq += track_ids.get(tid, []) + [sep]
        for j, cand in enumerate([row["pos_id"]] + row["neg_ids"]):
            cand_ids = track_ids.get(cand, [])[:CAND_MAX]
            room = max(0, MAXLEN - len(cand_ids) - 3)
            ctx_part = ctx_seq[:room]
            seq = [cls] + cand_ids + [sep] + ctx_part + [sep]
            seq = seq[:MAXLEN]
            at = g * per + j
            ids[at, :len(seq)] = seq
            mask[at, :len(seq)] = 1
            types[at, :len(seq)] = [0] * (len(cand_ids) + 2) + [1] * (len(ctx_part) + 1)
            labels[at] = 1 if j == 0 else 0
    path = TEXT / split
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "input_ids.npy", ids)
    np.save(path / "attention_mask.npy", mask)
    np.save(path / "token_type_ids.npy", types)
    np.save(path / "labels.npy", labels)
    (path / "meta.json").write_text(
        json.dumps({"groups": len(rows), "k": k, "domains": group_domains})
    )
    print(f"{split}: {len(rows):,} groups / {total:,} pairs", flush=True)


def build(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    frames = [pl.read_parquet(OUT / f"{s}.parquet") for s in ("train", "val", "test")]
    meta = _metadata()
    feats = _features(frames)
    ids = set(feats)
    track_ids = {}
    for tid in ids:
        track_ids[tid] = tokenizer(
            _text(meta, feats.get(tid), tid), add_special_tokens=False,
            truncation=True, max_length=CAND_MAX,
        )["input_ids"]
    print(f"track texts: {len(track_ids):,}", flush=True)
    TEXT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        _build_split(split, tokenizer, meta, feats, track_ids)


# ------------------------------------------------------------------ training

def _load(split: str):
    root = TEXT / split
    meta = json.loads((root / "meta.json").read_text())
    ids = np.load(root / "input_ids.npy", mmap_mode="r")
    mask = np.load(root / "attention_mask.npy", mmap_mode="r")
    types = np.load(root / "token_type_ids.npy", mmap_mode="r")
    labels = np.load(root / "labels.npy")
    return ids, mask, types, labels, meta


class Pairs:
    def __init__(self, ids, mask, types, labels):
        self.ids, self.mask, self.types, self.labels = ids, mask, types, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        import torch
        return (
            torch.from_numpy(self.ids[i].astype(np.int64)),
            torch.from_numpy(self.mask[i].astype(np.int64)),
            torch.from_numpy(self.types[i].astype(np.int64)),
            torch.tensor(float(self.labels[i])),
        )


def _metrics(ranks):
    ranks = np.asarray(ranks, float)
    ndcg = np.where(ranks <= 5, 1.0 / np.log2(ranks + 1), 0.0)
    return {"n": len(ranks), "mrr": float((1 / ranks).mean()),
            "hit@1": float((ranks <= 1).mean()), "hit@5": float((ranks <= 5).mean()),
            "ndcg@5": float(ndcg.mean())}


def _score(model, loader, device):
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


def _eval(model, split, device, batch=512, exclude=()):
    import torch
    from torch.utils.data import DataLoader
    ids, mask, types, labels, meta = _load(split)
    loader = DataLoader(Pairs(ids, mask, types, labels), batch_size=batch)
    scores = _score(model, loader, device)
    per = 1 + meta["k"]
    scores = scores.reshape(-1, per)
    ranks = (scores > scores[:, :1]).sum(1) + 1
    domains = np.asarray(meta["domains"])
    keep = np.array([d not in exclude for d in domains])
    result = {"all": _metrics(ranks[keep])}
    for domain in sorted(set(domains)):
        if domain in exclude:
            continue
        mask_d = domains == domain
        result[domain] = _metrics(ranks[mask_d])
    return result


def train(model_name: str, epochs: int = 2, batch: int = 128, lr: float = 2e-5,
          exclude: tuple[str, ...] = ()) -> None:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = model_name.split("/")[-1] + ("-no-mb" if "mb" in exclude else "")
    out = MODEL_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    tr = _load("train")
    if exclude:
        ids, mask, types, labels, meta = tr
        domains = np.asarray(meta["domains"])
        per = 1 + meta["k"]
        keep = [i for i, d in enumerate(domains) if d not in exclude]
        idx = np.concatenate([np.arange(g * per, (g + 1) * per) for g in keep])
        tr = (np.asarray(ids[idx]), np.asarray(mask[idx]), np.asarray(types[idx]),
              np.asarray(labels[idx]), meta)
    train_loader = DataLoader(Pairs(*tr[:4]), batch_size=batch, shuffle=True,
                              num_workers=4, pin_memory=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        from tqdm import tqdm
        for ids, mask, types, labels in tqdm(train_loader, desc=f"{tag} epoch {epoch}"):
            ids = ids.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            types = types.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=ids, attention_mask=mask, token_type_ids=types).logits.squeeze(-1)
                loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss) * len(labels)
        val = _eval(model, "val", device, exclude=exclude)
        print(f"{tag} epoch {epoch}: loss {total/len(train_loader.dataset):.4f} "
              f"val MRR {val['all']['mrr']:.4f} hit@1 {val['all']['hit@1']:.3f}", flush=True)
        if val["all"]["mrr"] > best:
            best = val["all"]["mrr"]
            model.save_pretrained(out)
    model = AutoModelForSequenceClassification.from_pretrained(out).to(device)
    results = {"val": _eval(model, "val", device, exclude=exclude),
               "test": _eval(model, "test", device)}
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"{tag} TEST all: {results['test']['all']}")
    for domain, m in results["test"].items():
        if domain != "all":
            print(f"  {domain}: {m}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("build", "train"))
    parser.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--exclude", default="")
    args = parser.parse_args()
    if args.command == "build":
        build(args.model)
    else:
        train(args.model, epochs=args.epochs, batch=args.batch,
              exclude=tuple(x.strip() for x in args.exclude.split(",") if x.strip()))


if __name__ == "__main__":
    main()
