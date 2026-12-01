"""Utilities for discovering and describing the available compute device."""
import torch


def get_device_options():
    """Return CPU always, and GPU when CUDA is available."""
    options = ["cpu"]
    if torch.cuda.is_available():
        options.append("cuda:0")
    return options


def get_device_info():
    """Return a dictionary describing CUDA availability and GPU hardware."""
    info = {
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": None,
        "gpu_memory_gb": None,
        "cuda_version": torch.version.cuda,
    }

    if info["cuda_available"]:
        info["gpu_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)

    return info


def synchronize_if_cuda(device):
    """Wait for queued CUDA work so timing measurements are accurate."""
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
