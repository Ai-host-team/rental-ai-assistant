"""Full-path warmed latency. Cached vectors must never be used here."""

import platform
import resource
import time

import numpy as np

from .contracts import GuestRequest
from .embeddings import synchronize


def benchmark(model, validation, repeats=3, sample_size=256, warmup=20):
    sample = validation.sample(min(sample_size, len(validation)), random_state=42)
    requests = [GuestRequest(text) for text in sample.instruction]
    for r in requests[:warmup]:
        model.predict(r)
    device = model.encoder.device
    latency, batch_latency = [], []
    for _ in range(repeats):
        for r in requests:
            synchronize(device)
            start = time.perf_counter()
            model.predict(r)
            synchronize(device)
            latency.append((time.perf_counter() - start) * 1000)
        for i in range(0, len(requests), 32):
            synchronize(device)
            start = time.perf_counter()
            model.predict_batch(requests[i : i + 32])
            synchronize(device)
            batch_latency.append(time.perf_counter() - start)
    # ru_maxrss is a process lifetime high-water mark, not isolated model RAM.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    import sys

    import torch

    accelerator = {}
    if device == "mps":
        accelerator = {
            "mps_allocated_mb": torch.mps.current_allocated_memory() / 1024**2,
            "mps_driver_allocated_mb": torch.mps.driver_allocated_memory() / 1024**2,
        }
    elif device == "cuda":
        accelerator = {
            "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2
        }
    return {
        **accelerator,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torch_threads": torch.get_num_threads(),
        "single_p50_ms": float(np.median(latency)),
        "single_p95_ms": float(np.percentile(latency, 95)),
        "batch_throughput_per_second": repeats * len(requests) / sum(batch_latency),
        "process_peak_ram_mb": rss / (1024**2 if sys.platform == "darwin" else 1024),
        "ram_scope": "process_lifetime_high_water_mark",
        "device": device,
        "sample_size": len(requests),
        "repeats": repeats,
        "batch_size": 32,
    }
