"""Build the INT8 ONNX folder of opensearch-neural-sparse-encoding-multilingual-v1.

1. Downloads the PyTorch checkpoint at a pinned revision.
2. Exports the masked-LM logits to ONNX (opset 17) with eager attention: the
   default SDPA attention of transformers 5 freezes the mask at trace time and
   the export then disagrees with PyTorch (cosine 0.87 to 0.94).
3. Quantizes the MatMul weights to INT8, per channel, with dynamic activations,
   except layer 9's FFN output projection, which stays in FP32: it alone carries
   most of the quantization error (cosine with FP32 0.950 -> 0.980, nDCG@10 on
   French Alloprof -1.7 -> -0.8 points), at no cost in speed.
4. Writes the folder to upload:

    dist/
      model.onnx               INT8 (503 MB)
      idf.json                 token -> weight, for inference-free queries
      tokenizer.json, tokenizer_config.json, special_tokens_map.json,
      config.json, vocab.txt   copied unchanged
      README.md                the Hugging Face model card (model_card.md)
      LICENSE, NOTICE
      build_manifest.json      source revision, tool versions, SHA-256

The FP32 export is kept in .work/fp32 for scripts/check.py.

Usage:  python scripts/build.py [--out dist]

Author: David Orel
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_REPO = "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"
# Pinned so that a rebuild gives the same file. Update on purpose only.
SOURCE_REVISION = "1e0f096c2b51c234f1d20725c793e1b5b6d556db"
KEEP_FP32 = ["/m/bert/encoder/layer.9/output/dense/MatMul"]
COPIED = ["idf.json", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json", "config.json", "vocab.txt"]
TOOLS = ("torch", "transformers", "onnxruntime", "onnx", "numpy")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source(cache: Path) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(SOURCE_REPO, revision=SOURCE_REVISION, cache_dir=str(cache),
                                  allow_patterns=["*.json", "vocab.txt", "model.safetensors"]))


def export_fp32(src: Path, out: Path) -> None:
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForMaskedLM.from_pretrained(src, attn_implementation="eager").eval()

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    ex = tok(["Bonjour le monde", "Une phrase un peu plus longue pour l'export"],
             padding=True, return_tensors="pt")
    out.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(Logits(model), (ex["input_ids"], ex["attention_mask"]),
                          str(out / "model.onnx"),
                          input_names=["input_ids", "attention_mask"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                                        "attention_mask": {0: "batch", 1: "seq"},
                                        "logits": {0: "batch", 1: "seq"}},
                          opset_version=17, dynamo=False)
    for name in COPIED:
        shutil.copy(src / name, out / name)


def quantize(fp32: Path, out: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(fp32 / "model.onnx", out / "model.onnx", weight_type=QuantType.QInt8,
                     per_channel=True, op_types_to_quantize=["MatMul"],
                     nodes_to_exclude=KEEP_FP32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--work", type=Path, default=ROOT / ".work")
    args = ap.parse_args()

    src = source(args.work / "hf")
    fp32 = args.work / "fp32"
    if fp32.exists():
        shutil.rmtree(fp32)
    print("exporting to ONNX", flush=True)
    export_fp32(src, fp32)

    out: Path = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    print("quantizing", flush=True)
    quantize(fp32, out)
    for name in COPIED:
        shutil.copy(src / name, out / name)
    shutil.copy(ROOT / "model_card.md", out / "README.md")
    shutil.copy(ROOT / "LICENSE", out / "LICENSE")
    shutil.copy(ROOT / "NOTICE", out / "NOTICE")

    manifest = {
        "source": {"repo": SOURCE_REPO, "revision": SOURCE_REVISION,
                   "weights_sha256": sha256(src / "model.safetensors")},
        "export": {"opset": 17, "attention": "eager", "output": "logits"},
        "quantization": {"method": "onnxruntime.quantization.quantize_dynamic",
                         "weight_type": "QInt8", "per_channel": True,
                         "op_types_to_quantize": ["MatMul"], "kept_in_fp32": KEEP_FP32},
        "tools": {p: version(p) for p in TOOLS},
        "python": sys.version.split()[0],
        "files": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
    }
    (out / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                             encoding="utf-8")
    size = (out / "model.onnx").stat().st_size / 1e6
    print(f"wrote {out} (model.onnx {size:.0f} MB, "
          f"sha256 {manifest['files']['model.onnx'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
