# Optional semantic encoder

MEMORA can use the Apache-2.0 **sentence-transformers/all-MiniLM-L6-v2** encoder through its quantized ONNX graphs.

The model is not checked into Git. The first construction of `MiniLMOnnxEmbedder` downloads only the platform-specific graph and tokenizer from an immutable Hugging Face revision:

- Repository: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Revision: `5641a7880f40ebf4035d05e60c5f9b7a9c272c84`
- x86-64 AVX2 graph: `onnx/model_quint8_avx2.onnx`, 23 MB, SHA-256 `b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21`
- ARM64 graph: `onnx/model_qint8_arm64.onnx`, 23 MB, SHA-256 `4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474`
- Output: 384-dimensional normalized vectors; maximum sequence length: 256 word pieces.

Install the optional runtime:

```bash
pip install -e ".[semantic]"
```

Enable it for the API process:

```bash
MEMORA_SEMANTIC_ENABLED=1 uvicorn memora.api.app:app --workers 1
```

The model is downloaded and warmed before the ASGI app accepts requests. Keep one worker per SQLite database; multiple workers have independent in-memory model runtimes and connection pools. After the first download, the Hugging Face cache allows restarts without network access.

The model card describes an English sentence-similarity encoder. It is not an instruction-following model: it does not extract entities, resolve pronouns, infer speakers, or emit structured claims. Continue to use the provider-neutral extractor contract for that work. Evaluate real conversations in the languages MEMORA will receive before treating similarity values as meaningful.

For existing databases, backfill embeddings with:

```bash
memora --database data/memora.sqlite3 semantic-index --limit 1000
```

The vectors and locality-sensitive hash buckets are derived SQLite data. They are model-versioned and rebuildable; source episodes and claims remain canonical.
