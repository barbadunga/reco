"""Cross-process exclusion and measurements for local model work."""

import fcntl
import gc
import json
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import torch


@contextmanager
def model_lease(data_dir: Path):
    """All project model allocations must hold this non-blocking process lock."""
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "model.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "Another Reco model process is active; retry after it exits"
            ) from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def require_device(device: str):
    if device not in ("cpu", "cuda"):
        raise ValueError("M0 supports cpu or cuda; MPS is not a validated backend")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable: use the target Ubuntu host, or explicitly --device cpu"
        )
    if device == "cuda":
        # A real kernel catches unsupported Blackwell wheels/driver combinations.
        x = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
        assert float((x @ x)[0, 0]) == 16
        torch.cuda.synchronize()


def require_ollama_idle():
    """Conservative M0 mode: don't allocate beside an independently resident Ollama model."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=2) as response:
            models = json.load(response).get("models", [])
    except urllib.error.URLError:
        return
    if models:
        raise RuntimeError("Ollama has resident models. Stop them with ollama stop MODEL first.")


def release_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def measurement(result: dict, device: str):
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    try:
        yield
    finally:
        if device == "cuda":
            torch.cuda.synchronize()
        result.update(
            seconds=time.perf_counter() - start,
            peak_cuda_allocated_bytes=(
                torch.cuda.max_memory_allocated() if device == "cuda" else None
            ),
            peak_cuda_reserved_bytes=(
                torch.cuda.max_memory_reserved() if device == "cuda" else None
            ),
        )
