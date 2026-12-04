"""Reproducibility helpers: seeding, thread control and environment fingerprinting."""

from __future__ import annotations

import hashlib
import os
import platform
import random
import re
import subprocess
import sys
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def set_threads(n: int | None) -> int:
    if n:
        torch.set_num_threads(int(n))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # can only be set once per process
    return torch.get_num_threads()


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _cpu_flags() -> list[str]:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags") or line.startswith("Features"):
                    flags = line.split(":", 1)[1].split()
                    keep = re.compile(r"^(avx.*|amx.*|fma|sse4_2|neon|asimd.*|sve.*|f16c)$")
                    return sorted(f for f in flags if keep.match(f))
    except OSError:
        pass
    return []


def _caches() -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        txt = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5).stdout
        for line in txt.splitlines():
            if "cache" in line.lower() and ":" in line:
                k, v = line.split(":", 1)
                out[k.strip()] = v.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def _total_ram_gb() -> float:
    try:
        import psutil

        return round(psutil.virtual_memory().total / 2**30, 2)
    except ImportError:
        return float("nan")


def machine_id() -> str:
    """Short, anonymised machine identifier (hash of hostname + CPU model)."""
    raw = f"{platform.node()}|{_cpu_model()}".encode()
    return hashlib.sha1(raw).hexdigest()[:10]


def environment_info() -> dict[str, Any]:
    return {
        "machine_id": os.environ.get("LT_MACHINE_ID", machine_id()),
        "cpu_model": _cpu_model(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_flags": _cpu_flags(),
        "caches": _caches(),
        "ram_gb": _total_ram_gb(),
        "torch_threads": torch.get_num_threads(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "mkldnn": torch.backends.mkldnn.is_available(),
        "mkl": torch.backends.mkl.is_available(),
        "cuda_available": torch.cuda.is_available(),
        "cpu_capability": _cpu_capability(),
    }


def _cpu_capability() -> str:
    try:
        return torch.backends.cpu.get_cpu_capability()
    except AttributeError:
        return "unknown"
