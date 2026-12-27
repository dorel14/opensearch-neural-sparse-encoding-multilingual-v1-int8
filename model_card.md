---
license: apache-2.0
language:
  - en
  - fr
  - es
  - ru
  - ar
  - zh
  - ja
  - ko
  - fa
  - fi
  - hi
  - id
  - sw
  - te
  - bn
base_model: opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1
library_name: onnx
pipeline_tag: feature-extraction
tags:
  - learned-sparse-retrieval
  - splade
  - inference-free
  - sparse-encoder
  - onnx
  - int8
  - quantized
  - libembedding
---

# opensearch-neural-sparse-encoding-multilingual-v1-int8

INT8 ONNX build of [opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1](https://huggingface.co/opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1), a multilingual learned sparse retrieval model (15 languages, French included). It runs **about 3.6 times faster on CPU** than the FP32 export, within 1 point of nDCG@10.

It is made for [libembedding-ng](https://github.com/dorel14/libembedding-ng), and works with any ONNX Runtime code.

## Asymmetric: queries need no model

- **Documents** go through the model. The vector is `log(1 + relu(logits))`, maxed over the tokens, with the special tokens set to zero. There are 105 879 vocabulary terms.
- **Queries** are *inference-free*: tokenize the query, drop the special tokens, and weight each distinct token by `idf.json`. No model runs.
- **Score:** the dot product of the query and document vectors.

Encoding queries with the model instead costs 5.4 points of nDCG@10 in the measurement below.

## What changed from the source

- The PyTorch checkpoint, at a pinned revision, is exported to ONNX: masked-LM logits, opset 17, eager attention. The export matches PyTorch: cosine ≥ 0.9999 on every check text.
- **Quantization:** the MatMul weights are quantized to INT8, per channel, with dynamic activations (`onnxruntime.quantization.quantize_dynamic`, ONNX Runtime 1.31.0). **The FFN output projection of encoder layer 9 stays in FP32**, because it alone carries most of the quantization error.
- **Unchanged:** `idf.json`, the tokenizer and the configuration files are copied as they are.
- **Reproducible:** the recipe and its checks are at [dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8](https://github.com/dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8). `build_manifest.json` lists the source revision, the tool versions and the SHA-256 of every file.

## Quality (French)

[mteb/AlloprofRetrieval](https://huggingface.co/datasets/mteb/AlloprofRetrieval), test split: 300 queries, 1 000 documents (the relevant ones first), 512 tokens, queries weighted by IDF. MIRACL was not used, because the source model was trained on it.

| | nDCG@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0.4289 | 0.8033 | 0.3747 |
| FP32 | 0.5485 | 0.8833 | 0.4900 |
| INT8, every MatMul | 0.5312 | 0.8867 | 0.4694 |
| **INT8, this model** | **0.5402** | **0.8867** | **0.4807** |

The difference with FP32 is −0.008 nDCG@10. Its 95 % confidence interval (paired bootstrap) is −0.018 to +0.001, so it is not significant. The term weights do change, though (mean cosine 0.98 with FP32): encode documents with the same file you index with.

## Speed

24 French documents of about 500 tokens, one text per run, ONNX Runtime 1.31.0, 2-vCPU Xeon with AVX-512 VNNI:

| | FP32 | INT8 (this model) |
|---|---:|---:|
| documents/s, 1 thread | 0.79 | 2.46 |
| documents/s, 2 threads | 1.23 | 4.40 |
| file | 995 MB | 503 MB |

The file stays large because the 105 879 × 768 embedding table is kept in FP32.

## One text per run

The graph uses `DynamicQuantizeLinear`, so the INT8 scale of each activation is computed over the whole input tensor. In a padded batch, a document's weights would therefore depend on the other documents. **Encode one document per run** if vectors must be reproducible. libembedding-ng does this by itself for such a graph.

## Usage

With libembedding-ng:

```python
from libembedding import SparseTextEmbedding

model = SparseTextEmbedding("dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8")
docs = model.embed(["Paris est la capitale de la France."], prune_ratio=0.1)
[query] = model.query_embed(["Quelle est la capitale de la France ?"])  # no model run
```

With ONNX Runtime directly:

```python
import json
import numpy as np, onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

path = snapshot_download("dorel14/opensearch-neural-sparse-encoding-multilingual-v1-int8")
tok = Tokenizer.from_file(f"{path}/tokenizer.json")
tok.no_padding()
tok.enable_truncation(512)
special = {tok.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]")}
idf = json.load(open(f"{path}/idf.json"))
sess = ort.InferenceSession(f"{path}/model.onnx", providers=["CPUExecutionProvider"])

def document(text):
    ids = np.array([tok.encode(text).ids], dtype=np.int64)
    logits = sess.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
    weights = np.log1p(np.maximum(logits.max(axis=0), 0))
    weights[list(special)] = 0
    return weights                                    # one weight per vocabulary term

def query(text):
    tokens = set(tok.encode(text, add_special_tokens=False).tokens)
    return {tok.token_to_id(t): idf[t] for t in tokens if idf.get(t, 0) > 0}
```

## License and credits

Apache-2.0, like the source model, by the OpenSearch Project. See `NOTICE` for what this copy changes.
