"""Check the build before it is published.

On a fixed set of texts in ten languages, one text per run, document vectors
are log(1 + relu(logits)) maxed over the tokens, special tokens set to zero.
The build fails unless:

  * the FP32 export matches PyTorch (cosine >= 0.9999 on every text);
  * the INT8 graph uses DynamicQuantizeLinear (libembedding then runs one text
    per call, so a vector never depends on its neighbours);
  * INT8 against FP32: mean cosine >= 0.97, lowest >= 0.95, and the ten
    heaviest terms overlap by at least 7 on average;
  * idf.json gives a weight to every vocabulary token.

Usage:  python scripts/check.py [--dist dist]

Author: David Orel
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import ROOT, source

TEXTS = [
    "Paris est la capitale et la ville la plus peuplée de France.",
    "Comment réinitialiser un routeur aux paramètres d'usine ?",
    "La photosynthèse transforme l'énergie lumineuse en énergie chimique.",
    "Le théorème de Pythagore relie les longueurs des côtés d'un triangle rectangle.",
    "Quelle est la différence entre un nombre premier et un nombre composé ?",
    "La Révolution française a commencé en 1789 avec la prise de la Bastille.",
    "Les fractions équivalentes représentent la même quantité.",
    "Pour conjuguer un verbe du premier groupe au futur, on ajoute les terminaisons à l'infinitif.",
    ("La cellule végétale possède une paroi, des chloroplastes et une grande vacuole, "
     "contrairement à la cellule animale, ce qui lui permet de faire la photosynthèse "
     "et de garder sa forme même lorsqu'elle manque d'eau."),
    "What is the capital of France?",
    "The mitochondria is the powerhouse of the cell.",
    "Aspirin reduces the risk of heart attack in some patients.",
    ("A sparse retrieval model assigns a weight to vocabulary terms, so that an inverted "
     "index can answer a query by summing the weights of the terms it shares with a document."),
    "¿Cuál es la capital de España?",
    "Die Hauptstadt von Deutschland ist Berlin.",
    "日本の首都は東京です。",
    "Столица России — Москва.",
    "عاصمة مصر هي القاهرة",
    "北京是中国的首都。",
    "서울은 한국의 수도입니다.",
    "Helsinki on Suomen pääkaupunki.",
    "La capitale de l'Italie est Rome, et celle du Portugal est Lisbonne.",
]


def doc_vector(logits: np.ndarray, special: list[int]) -> np.ndarray:
    v = np.log1p(np.maximum(logits.max(axis=0), 0))
    v[special] = 0
    return v


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> int:
    import onnx
    import onnxruntime as ort
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForMaskedLM

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dist", type=Path, default=ROOT / "dist")
    ap.add_argument("--work", type=Path, default=ROOT / ".work")
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(args.dist / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(512)
    tokens_map = json.loads((args.dist / "special_tokens_map.json").read_text(encoding="utf-8"))
    special = sorted({tok.token_to_id(v if isinstance(v, str) else v["content"])
                      for v in tokens_map.values()})

    def session(path: Path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        return ort.InferenceSession(str(path / "model.onnx"), so,
                                    providers=["CPUExecutionProvider"])

    def run(sess, ids):
        x = np.array([ids], dtype=np.int64)
        return sess.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})[0][0]

    torch_model = AutoModelForMaskedLM.from_pretrained(source(args.work / "hf")).eval()
    fp32, int8 = session(args.work / "fp32"), session(args.dist)
    export_cos, cos, overlap = [], [], []
    for text in TEXTS:
        ids = tok.encode(text).ids
        with torch.no_grad():
            ref = torch_model(input_ids=torch.tensor([ids]),
                              attention_mask=torch.ones(1, len(ids), dtype=torch.long)).logits[0].numpy()
        a = doc_vector(run(fp32, ids), special)
        export_cos.append(cosine(doc_vector(ref, special), a))
        b = doc_vector(run(int8, ids), special)
        cos.append(cosine(a, b))
        overlap.append(len(set(np.argsort(-a)[:10]) & set(np.argsort(-b)[:10])))

    ops = {n.op_type for n in onnx.load(str(args.dist / "model.onnx"),
                                        load_external_data=False).graph.node}
    idf = json.loads((args.dist / "idf.json").read_text(encoding="utf-8"))
    report = {
        "texts": len(TEXTS),
        "export_cosine_min": round(min(export_cos), 6),
        "dynamic_quantize_linear": "DynamicQuantizeLinear" in ops,
        "int8_cosine_mean": round(float(np.mean(cos)), 4),
        "int8_cosine_min": round(float(np.min(cos)), 4),
        "top10_overlap_mean": round(float(np.mean(overlap)), 2),
        "idf_entries": len(idf),
        "vocab_size": tok.get_vocab_size(),
    }
    report["passed"] = bool(
        report["export_cosine_min"] >= 0.9999 and report["dynamic_quantize_linear"]
        and report["int8_cosine_mean"] >= 0.97 and report["int8_cosine_min"] >= 0.95
        and report["top10_overlap_mean"] >= 7 and report["idf_entries"] == report["vocab_size"])
    print(json.dumps(report, indent=2))
    (args.dist / "check_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                 encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
