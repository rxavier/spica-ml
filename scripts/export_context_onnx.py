import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from onnxruntime.quantization import QuantType, quantize_dynamic
import onnxruntime as ort
from spica_transitions.context import _metrics

def export(model_dir: Path, out_dir: Path, max_len: int = 512):
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    tok = AutoTokenizer.from_pretrained(model_dir)
    dummy = tok("a track", "a context", padding="max_length", truncation=True,
                max_length=max_len, return_tensors="pt")
    inputs = (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, inputs, out_dir / "model.onnx",
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"], opset_version=17,
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                      "attention_mask": {0: "batch", 1: "seq"},
                      "token_type_ids": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}})
    quantize_dynamic(out_dir / "model.onnx", out_dir / "model_quantized.onnx",
                     weight_type=QuantType.QInt8)
    tok.save_pretrained(out_dir)
    print("size MB", round((out_dir / "model_quantized.onnx").stat().st_size / 1e6, 2), flush=True)

def evaluate(model_dir: Path, out_dir: Path, n_values=(1, 3, 6), batch=64):
    sess = ort.InferenceSession(str(out_dir / "model_quantized.onnx"),
                                providers=["CPUExecutionProvider"])
    results = {}
    for n in n_values:
        root = Path("data/final/text_n3/test") / f"n{n}"
        ids = np.load(root / "input_ids.npy", mmap_mode="r")
        mask = np.load(root / "attention_mask.npy", mmap_mode="r")
        types = np.load(root / "token_type_ids.npy", mmap_mode="r")
        meta = json.loads((Path("data/final/text_n3/test") / "meta.json").read_text())
        scores = []
        for start in range(0, len(ids), batch):
            feed = {
                "input_ids": np.asarray(ids[start:start+batch], np.int64),
                "attention_mask": np.asarray(mask[start:start+batch], np.int64),
                "token_type_ids": np.asarray(types[start:start+batch], np.int64),
            }
            scores.append(sess.run(None, feed)[0].squeeze(-1))
        scores = np.concatenate(scores).reshape(-1, 1 + meta["k"])
        ranks = (scores > scores[:, :1]).sum(1) + 1
        results[str(n)] = _metrics(ranks)
        print(f"n={n}", results[str(n)], flush=True)
    (out_dir / "metrics_onnx.json").write_text(json.dumps(results, indent=2))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--skip-eval", action="store_true")
    args = p.parse_args()
    model_dir, out_dir = Path(args.model), Path(args.out)
    export(model_dir, out_dir, args.max_len)
    if not args.skip_eval:
        evaluate(model_dir, out_dir)

if __name__ == "__main__":
    main()
