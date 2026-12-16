# MEMORA latency and memory budget

## Targets versus guarantees

The deployment target is less than 100 ms warm p95 for `/v1/bc` and less than 1 GB peak RSS for the complete MEMORA process, including the semantic model. These are acceptance targets, not guarantees. They depend on CPU, database size, operating-system load, request length and concurrency.

Cold startup is not part of the 100 ms request target: the ONNX graph must be downloaded (on first use) and loaded once before requests begin. The external extraction provider must remain disabled on the hot path because model/API inference may take substantially longer than 100 ms.

MiniLM truncates each embedding input to 256 word pieces. MEMORA splits noisy paragraphs into at most eight sentence/quote fragments, each capped at 512 characters; remaining content is bounded and merged into the final fragment.

## Keep the hot path bounded

- Warm one local ONNX session during process startup.
- Use one Uvicorn worker per database and 1–2 ONNX intra-op threads.
- Limit semantic query fragments to eight per request.
- Probe indexed LSH buckets and rerank at most a bounded set of candidates.
- Keep graph traversal bounded to two hops.
- Keep external extraction opt-in; use `run_extraction=false` for the fast combined operation.

## Enforce the absolute memory ceiling outside Python

A Python process cannot guarantee a hard RSS ceiling on every operating system. Enforce the 1 GB maximum with a process supervisor/container and leave headroom for the OS and filesystem cache.

Example Linux Docker limit:

```bash
docker run --memory=768m --memory-swap=768m ...
```

Example systemd service setting:

```ini
[Service]
MemoryMax=768M
MemorySwapMax=0
```

The 768 MB limit intentionally provides headroom beneath the 1 GB hard maximum. If the deployment needs additional memory for other co-located services, lower the service limit further.

## Measure on the target machine

After installing the `semantic` extra, run:

```bash
python benchmarks/bench_semantic.py --episodes 500 --queries 100 --threads 2
```

The benchmark downloads and warms MiniLM, builds a synthetic corpus, and reports p50/p95/p99 BC latency plus current/peak RSS. It includes explicit pass/fail checks for p95 below 100 ms and peak RSS below 1 GB. Repeat it with the expected production database size and load. The benchmark is intentionally opt-in because it downloads model assets and results are hardware-specific.

Do not claim the targets are met until the target deployment passes with the model warmed and realistic input sizes/concurrency.
