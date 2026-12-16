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


## Optional extraction provider

MiniLM embeddings support similarity retrieval; they do not extract claims. For structured extraction, MEMORA includes an optional DeepSeek Chat Completions adapter. It requests JSON mode, disables thinking for this extraction call, then validates the returned object against MEMORA's schema and exact source evidence offsets.

Configure the API process with `MEMORA_DEEPSEEK_API_KEYS`, a JSON object mapping opaque provider IDs to secrets. The default model is `deepseek-flash`; `MEMORA_DEEPSEEK_MODEL`, `MEMORA_DEEPSEEK_BASE_URL`, `MEMORA_DEEPSEEK_TIMEOUT_SECONDS`, `MEMORA_DEEPSEEK_MAX_TOKENS` and `MEMORA_DEEPSEEK_COOLDOWN_SECONDS` are optional overrides. Keys remain in process environment/secret storage and are not written to SQLite. Every extraction request sends the full episode text to the configured endpoint; only enable this for data approved for external processing. The adapter rejects HTTP redirects to prevent forwarding bearer credentials to a different origin.

Extraction is opt-in. The `/v1/bc` request must set `run_extraction: true`, or call `POST /v1/episodes/{episode_id}/extract`. The provider pool observes the per-instance cooldown. A successful JSON response is only a proposal: invalid evidence spans, attribution or schema are rejected by MEMORA.


## Local Phase 3A entity-span student

The first student is a dependency-light CPU model, not an embedding encoder or instruction-following model. It uses an averaged perceptron to detect source-extractive entity spans and classify coarse entity types. It intentionally returns an empty claims array; it does not infer relations, evidence, attribution, polarity, time, aliases or entity coreference.

CI trains it from the 30-record GPT-6 distillation train export and selects/reports against the 10-record validation export. The resulting `gpt6-entity-student-phase3a` artifact contains `entity-student-v1.json`, validation predictions and a teacher-agreement report. The 10-record test set is not used by this job.

To opt into the model in the default API app, set:

```bash
export MEMORA_STUDENT_MODEL_PATH=/path/to/entity-student-v1.json
uvicorn memora.api.app:app --workers 1
```

When this variable is unset, the existing optional DeepSeek provider remains the default. The student's mention confidence is a fixed, uncalibrated placeholder; do not interpret it as a probability. GPT teacher agreement is not a substitute for independent human reference labels.
