"""Hardware selection (CUDA GPU > Apple-silicon MPS > CPU), precision, and out-of-memory back-off.

torch is imported lazily so the offline smoke test and unit tests run without it.
"""
from __future__ import annotations

from typing import Callable, Sequence, TypeVar

from .core import LOG

T = TypeVar("T")


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available() and mps.is_built():
        return "mps"
    return "cpu"


def _mps_supports_bf16() -> bool:
    import torch

    try:
        a = torch.ones(4, 4, dtype=torch.bfloat16, device="mps")
        return bool(torch.isfinite((a @ a).float()).all().item())
    except Exception:  # noqa: BLE001 - older macOS / torch
        return False


def inference_dtype(device: str, want: str = "bfloat16"):
    """Fast but safe dtype for generation on each device type."""
    import torch

    if device == "cuda":
        if want == "bfloat16" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16 if want in ("bfloat16", "float16") else torch.float32
    if device == "mps":
        return torch.bfloat16 if want != "float32" and _mps_supports_bf16() else torch.float32
    return torch.float32


def train_precision(device: str, want: str = "bfloat16"):
    """(load dtype, bf16 flag, fp16 flag) for the HF Trainer. Mixed precision only on CUDA;
    MPS and CPU train in float32 (the most robust choice for LoRA on those back ends)."""
    import torch

    if device == "cuda":
        bf16 = want == "bfloat16" and torch.cuda.is_bf16_supported()
        fp16 = not bf16 and want in ("bfloat16", "float16")
        return (torch.bfloat16 if bf16 else torch.float16 if fp16 else torch.float32), bf16, fp16
    return torch.float32, False, False


def is_oom(err: BaseException) -> bool:
    msg = str(err).lower()
    return type(err).__name__ == "OutOfMemoryError" or "out of memory" in msg or "mps backend out of memory" in msg


def free_memory() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if getattr(torch, "mps", None) is not None and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def run_in_batches(items: Sequence[T], fn: Callable[[list[T]], list], batch_size: int,
                   on_oom: Callable[[], None] = free_memory, log_every: int = 10) -> list:
    """Apply ``fn`` to consecutive batches; on out-of-memory, split the failing batch in half and retry
    (down to single items). Returns outputs in input order."""
    out: list = []
    start, n_batches = 0, 0
    bs = max(1, batch_size)
    while start < len(items):
        chunk = list(items[start:start + bs])
        try:
            out.extend(fn(chunk))
            start += len(chunk)
            n_batches += 1
            if log_every and n_batches % log_every == 0:
                LOG.info("  processed %d/%d", start, len(items))
        except Exception as e:  # noqa: BLE001
            if not is_oom(e) or bs == 1:
                raise
            on_oom()
            bs = max(1, bs // 2)
            LOG.warning("Out of memory; retrying with batch size %d", bs)
    return out


def fit_with_backoff(build_and_train: Callable[[int, int], T], batch_size: int, grad_accum: int,
                     on_oom: Callable[[], None] = free_memory, what: str = "training") -> T:
    """Call ``build_and_train(batch_size, grad_accum)``; on OOM halve the batch and double accumulation
    (same effective batch) up to batch size 1."""
    bs, acc = max(1, batch_size), max(1, grad_accum)
    while True:
        try:
            return build_and_train(bs, acc)
        except Exception as e:  # noqa: BLE001
            if not is_oom(e) or bs == 1:
                raise
            on_oom()
            bs, acc = max(1, bs // 2), acc * 2
            LOG.warning("%s ran out of memory; retrying with batch_size=%d grad_accum=%d", what, bs, acc)
