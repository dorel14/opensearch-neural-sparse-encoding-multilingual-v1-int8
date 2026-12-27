# opensearch-neural-sparse-encoding-multilingual-v1-int8

This repository holds the build recipe of [dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8](https://huggingface.co/dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8): an INT8 ONNX build of the multilingual sparse retrieval model [opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1). It is made for [libembedding-ng](https://github.com/dorel14/libembedding-ng).

Hugging Face holds the files. The model is never committed here: GitHub Actions rebuilds it from the pinned PyTorch checkpoint, checks it, and uploads it.

## What the build does

1. Downloads the checkpoint at the revision pinned in `scripts/build.py`.
2. Exports the masked-LM logits to ONNX (opset 17) with **eager attention**. With the default SDPA attention of transformers 5, the mask is frozen at trace time, and the export disagrees with PyTorch (cosine 0.87–0.94).
3. Quantizes the MatMul weights to INT8, per channel, with dynamic activations. **The FFN output projection of layer 9 stays in FP32**: it alone carries most of the error. Measured on French Alloprof in [libembedding-ng#220](https://github.com/dorel14/libembedding-ng/issues/220):
   - cosine with FP32: 0.950 → 0.980;
   - nDCG@10 against FP32: −1.7 → −0.8 points;
   - no change in speed.
4. Checks the build with `scripts/check.py`, on 22 texts in 10 languages, one per run. The build fails unless:
   - the FP32 export matches PyTorch (cosine ≥ 0.9999);
   - the INT8 graph has `DynamicQuantizeLinear`;
   - INT8 against FP32 has a mean cosine ≥ 0.97, a lowest cosine ≥ 0.95, and on average at least 7 of the 10 heaviest terms in common;
   - `idf.json` covers the whole vocabulary.
5. Writes `dist/`:
   - the model and `idf.json` (the query weights);
   - the unchanged tokenizer and config files;
   - the model card (`model_card.md` becomes `README.md`), `LICENSE` and `NOTICE`;
   - `build_manifest.json` and `check_report.json`.

## Sync with Hugging Face

`.github/workflows/publish.yml` builds, checks and uploads `dist/` to the Hugging Face repo:
- on a push to `main` that changes the recipe;
- on a `v*` tag;
- by hand (*Actions* → *Build and publish* → *Run workflow*).

It needs the repository secret **`HF_TOKEN`**: a Hugging Face token with write access to `dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8`. Without it, the workflow builds and checks, and uploads nothing.

Edit the model card in `model_card.md` here, not on Hugging Face: the next upload overwrites the Hub copy.

## Build locally (PowerShell)

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python scripts/build.py
python scripts/check.py
```

The build needs about 5 GB of RAM.

## License

Apache-2.0, like the source model. See `LICENSE` and `NOTICE`.
