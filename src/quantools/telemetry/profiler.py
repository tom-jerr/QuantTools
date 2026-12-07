from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Literal

import torch

StageName = Literal["io_decode", "comm", "compute", "export"]
_VALID_STAGES: tuple[StageName, ...] = ("io_decode", "comm", "compute", "export")


class StageProfiler:
    """Thread-safe per-unit wall-time and CUDA peak-memory profiler."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._timings: dict[str, dict[str, float]] = {}
        self._peak_cuda_mb: dict[str, dict[str, float]] = {}

    @contextmanager
    def record(self, unit_name: str, stage: StageName) -> Iterator[None]:
        """Time a unit stage and track peak CUDA memory on the main thread when CUDA is active."""
        if stage not in _VALID_STAGES:
            raise ValueError(f"Unsupported profiler stage: {stage!r}")

        # Avoid resetting global CUDA peak stats from a background prefetch thread.
        track_cuda = torch.cuda.is_available() and threading.current_thread() is threading.main_thread()
        if track_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        try:
            yield
        finally:
            if track_cuda:
                torch.cuda.synchronize()
                peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            else:
                peak_mb = 0.0
            elapsed = time.perf_counter() - t0

            with self._lock:
                unit_timings = self._timings.setdefault(unit_name, {s: 0.0 for s in _VALID_STAGES})
                unit_timings[stage] += elapsed
                if track_cuda:
                    unit_mem = self._peak_cuda_mb.setdefault(unit_name, {})
                    unit_mem[stage] = max(unit_mem.get(stage, 0.0), peak_mb)

    def summary(self) -> dict[str, dict[str, float]]:
        """Return accumulated wall-time (seconds) and peak CUDA memory (MB) per unit."""
        with self._lock:
            out: dict[str, dict[str, float]] = {}
            for unit_name, timings in self._timings.items():
                entry = dict(timings)
                for stage, peak_mb in self._peak_cuda_mb.get(unit_name, {}).items():
                    entry[f"{stage}_peak_cuda_mb"] = peak_mb
                out[unit_name] = entry
            return out

    def save_json(self, path: Path) -> None:
        """Persist the profiler summary dictionary to a JSON file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.summary(), indent=2), encoding="utf-8")
