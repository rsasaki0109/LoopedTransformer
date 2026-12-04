"""Process resource monitoring: peak RSS (sampled) and CPU utilisation."""

from __future__ import annotations

import resource
import threading
import time
from dataclasses import dataclass

import psutil


def current_rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20


def peak_rss_mb() -> float:
    """Lifetime peak RSS of this process reported by the kernel (Linux: KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


@dataclass
class MonitorResult:
    wall_s: float
    cpu_s: float
    cpu_util: float  # cpu_s / wall_s  (1.0 == one fully busy core)
    peak_rss_mb: float
    start_rss_mb: float


class ResourceMonitor:
    """Context manager that samples RSS in a background thread.

    ``ru_maxrss`` is a lifetime maximum (includes import of torch etc.), so we also
    record the RSS at entry; ``peak - start`` approximates the memory attributable
    to the monitored region. Experiments run in a fresh subprocess for this reason.
    """

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self._proc = psutil.Process()
        self._stop = threading.Event()
        self._peak = 0.0
        self.result: MonitorResult | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self._peak = max(self._peak, self._proc.memory_info().rss / 2**20)
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "ResourceMonitor":
        self._start_rss = current_rss_mb()
        self._peak = self._start_rss
        ct = self._proc.cpu_times()
        self._cpu0 = ct.user + ct.system
        self._t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        wall = time.perf_counter() - self._t0
        ct = self._proc.cpu_times()
        cpu = ct.user + ct.system - self._cpu0
        peak = max(self._peak, current_rss_mb())
        self.result = MonitorResult(
            wall_s=wall,
            cpu_s=cpu,
            cpu_util=cpu / wall if wall > 0 else 0.0,
            peak_rss_mb=peak,
            start_rss_mb=self._start_rss,
        )
