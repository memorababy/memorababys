#!/usr/bin/env python3
"""Measure warm MEMORA BC latency and RSS with the pinned local MiniLM encoder.

This benchmark downloads the model once, builds a synthetic memory corpus, warms
the encoder, and reports p50/p95/p99 latency plus current/peak process RSS.
It is intentionally opt-in because it requires the optional semantic extra.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memora.bc import bc_text  # noqa: E402
from memora.config import Settings  # noqa: E402
from memora.ingest import ingest_text  # noqa: E402
from memora.semantic import MiniLMOnnxEmbedder, index_all_missing_embeddings  # noqa: E402
from memora.startup import initialize  # noqa: E402
from memora.storage.db import connect  # noqa: E402


def memory_mb() -> tuple[float, float]:
    status = Path("/proc/self/status")
    if status.exists():
        values: dict[str, float] = {}
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, raw, *_ = line.split()
                values[key.rstrip(":")] = int(raw) / 1024
        if "VmRSS" in values and "VmHWM" in values:
            return values["VmRSS"], values["VmHWM"]
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        if not ok:
            raise OSError("GetProcessMemoryInfo failed")
        return counters.WorkingSetSize / 1048576, counters.PeakWorkingSetSize / 1048576
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / (1024 * 1024) if platform.system() == "Darwin" else peak / 1024
    return peak_mb, peak_mb


def percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 10 <= args.episodes <= 20_000 or not 10 <= args.queries <= 10_000:
        raise SystemExit("--episodes must be 10..20000 and --queries 10..10000")

    started = time.perf_counter()
    embedder = MiniLMOnnxEmbedder(intra_op_threads=args.threads, max_batch_size=8)
    cold_load_seconds = time.perf_counter() - started

    query = (
        'No bro, that is unrelated. "I grab a stick and throw it near the dog." '
        'Hey guys relax. "Gabe Newell is the goat." '
        'The new game project is about robotics and autonomous vehicles.'
    )
    with tempfile.TemporaryDirectory(prefix="memora-bc-bench-") as directory:
        database_path = Path(directory) / "memory.sqlite3"
        settings = Settings(database_path=database_path, namespace="semantic-benchmark")
        initialize(database_path, settings)
        with connect(database_path, settings) as connection:
            for index in range(args.episodes):
                content = (
                    f"Synthetic note {index}: "
                    + (
                        "Alex adopted a dog and took it to a veterinary clinic."
                        if index % 4 == 0
                        else "Gabe Newell founded a video game company and led game development."
                        if index % 4 == 1
                        else "Robotics engineers are building autonomous navigation systems."
                        if index % 4 == 2
                        else "A person enjoys cooking pasta and listening to jazz music."
                    )
                )
                ingest_text(connection, settings, content, idempotency_key=f"bench-{index}")

            index_report = index_all_missing_embeddings(
                connection,
                settings,
                embedder,
                created_at="2026-12-16T00:00:00Z",
                episode_limit=args.episodes,
            )

            # Warm the tokenizer and ONNX session before timed requests.
            for warmup in range(3):
                bc_text(
                    connection,
                    settings,
                    query,
                    embedder=embedder,
                    store_input=False,
                    limit=args.limit,
                )

            timings: list[float] = []
            for index in range(args.queries):
                started = time.perf_counter()
                bc_text(
                    connection,
                    settings,
                    query,
                    embedder=embedder,
                    store_input=True,
                    limit=args.limit,
                    idempotency_key=f"bc-bench-{index}",
                )
                timings.append((time.perf_counter() - started) * 1000)

            current_rss_mb, peak_rss_mb = memory_mb()
            result = {
                "model_id": embedder.model_id,
                "model_cold_load_seconds": round(cold_load_seconds, 3),
                "episodes_indexed": index_report,
                "queries": len(timings),
                "bc_latency_ms": {
                    "p50": round(percentile(timings, 0.50), 2),
                    "p95": round(percentile(timings, 0.95), 2),
                    "p99": round(percentile(timings, 0.99), 2),
                    "mean": round(statistics.fmean(timings), 2),
                },
                "rss_current_mb": round(current_rss_mb, 2),
                "rss_peak_mb": round(peak_rss_mb, 2),
                "target_checks": {
                    "p95_under_100ms": percentile(timings, 0.95) < 100,
                    "peak_rss_under_1gb": peak_rss_mb < 1024,
                },
                "environment": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "cpu": platform.processor() or platform.machine(),
                    "episodes": args.episodes,
                },
                "note": "The benchmark uses synthetic data. Results are hardware/database-size specific.",
            }
            print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
