"""Repeatable inference timing for VisionPort v0.2 and v0.3."""
import time
import statistics
import numpy as np
import psutil
import torch

from visionport.detector import run_detection
from visionport.gpu_manager import synchronize_if_cuda


def benchmark_image(
    model,
    image,
    device="cpu",
    confidence=0.25,
    image_size=640,
    warmup_runs=3,
    measured_runs=20,
):
    """
    Warm up the model, then measure repeated inference.
    Latency values are milliseconds per image.
    """
    if measured_runs < 1:
        raise ValueError("measured_runs must be at least 1.")

    # Warm-up runs are excluded from the reported measurements.
    for _ in range(warmup_runs):
        run_detection(model, image, device, confidence, image_size)

    synchronize_if_cuda(device)

    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    latencies_ms = []

    # Measure each inference separately.
    for _ in range(measured_runs):
        synchronize_if_cuda(device)
        start = time.perf_counter()

        run_detection(model, image, device, confidence, image_size)

        synchronize_if_cuda(device)
        end = time.perf_counter()
        latencies_ms.append((end - start) * 1000.0)

    average_latency = statistics.mean(latencies_ms)
    median_latency = statistics.median(latencies_ms)
    p95_latency = float(np.percentile(latencies_ms, 95))

    # Aggregate throughput is measured across the complete timed loop.
    throughput_fps = 1000.0 / average_latency if average_latency > 0 else 0.0

    process = psutil.Process()
    ram_mb = process.memory_info().rss / (1024 ** 2)

    gpu_memory_mb = None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        gpu_memory_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    return {
        "device": str(device),
        "runs": measured_runs,
        "average_latency_ms": round(average_latency, 2),
        "median_latency_ms": round(median_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "throughput_fps": round(throughput_fps, 2),
        "process_ram_mb": round(ram_mb, 2),
        "gpu_peak_memory_mb": (
            round(gpu_memory_mb, 2) if gpu_memory_mb is not None else None
        ),
        "individual_latencies_ms": [round(x, 2) for x in latencies_ms],
    }
