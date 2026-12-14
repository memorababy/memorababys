#!/usr/bin/env python3
"""Measure MEMORA foundation process RSS after SQLite startup and migrations."""

from __future__ import annotations

import json
import os
import platform
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from memora import __version__  # noqa: E402
from memora.config import Settings  # noqa: E402
from memora.startup import initialize  # noqa: E402


def process_memory_metrics_mb() -> tuple[float, float]:
    """Return (current RSS, peak RSS) without adding a runtime dependency."""
    status_file = Path("/proc/self/status")
    if status_file.exists():
        values: dict[str, float] = {}
        for line in status_file.read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                key, raw_value, *_ = line.split()
                values[key.rstrip(":")] = int(raw_value) / 1024
        if "VmRSS" in values and "VmHWM" in values:
            return values["VmRSS"], values["VmHWM"]

    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        )
        if not ok:
            raise OSError("GetProcessMemoryInfo failed")
        return (
            counters.WorkingSetSize / (1024 * 1024),
            counters.PeakWorkingSetSize / (1024 * 1024),
        )

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; most Unix systems report KiB.
    peak_mb = peak / (1024 * 1024) if platform.system() == "Darwin" else peak / 1024
    return peak_mb, peak_mb


def main() -> int:
    before_current, before_peak = process_memory_metrics_mb()
    with tempfile.TemporaryDirectory(prefix="memora-m1-") as temp_dir:
        db_path = Path(temp_dir) / "baseline.sqlite3"
        settings = Settings(database_path=db_path)
        report = initialize(db_path, settings)
        after_current, after_peak = process_memory_metrics_mb()
        payload = {
            "milestone": 1,
            "memora_version": __version__,
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "platform": platform.platform(),
            "database_bytes": db_path.stat().st_size,
            "rss_before_startup_mb": round(before_current, 2),
            "rss_after_migrations_mb": round(after_current, 2),
            "rss_delta_mb": round(after_current - before_current, 2),
            "peak_rss_before_startup_mb": round(before_peak, 2),
            "peak_rss_after_migrations_mb": round(after_peak, 2),
            "integrity_ok": report.integrity.ok,
            "applied_migrations": list(report.applied_migrations),
            "note": "Process RSS is environment-specific; rerun on the target laptop before accepting its baseline.",
        }
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
