import sys
import threading

import psutil
import torch

_MB = 1024 * 1024


def _gpu_bytes() -> int:
    """Memory Metal or CUDA holds for this process; it is not all visible in resident memory."""
    mx = sys.modules.get("mlx.core")  # only once the MLX engine has loaded it
    if mx is not None:
        return mx.get_active_memory() + mx.get_cache_memory()
    if torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory()
    if torch.cuda.is_available():
        return torch.cuda.memory_reserved()
    return 0


class MemorySampler:
    """Records peak resident and GPU memory by polling. Very short spikes can be missed."""

    def __init__(self, interval_seconds: float = 0.02) -> None:
        self._process = psutil.Process()
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._peak = 0
        self._gpu_peak = 0

    def __enter__(self) -> "MemorySampler":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        self._thread.join()

    @property
    def peak_mb(self) -> float:
        self._sample()
        return round(self._peak / _MB, 1)

    @property
    def gpu_peak_mb(self) -> float | None:
        self._sample()
        return round(self._gpu_peak / _MB, 1) if self._gpu_peak else None

    def _sample(self) -> None:
        self._peak = max(self._peak, self._process.memory_info().rss)
        self._gpu_peak = max(self._gpu_peak, _gpu_bytes())

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()
