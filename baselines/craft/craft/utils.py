"""Evaluation and device helpers shared by the CRAFT Flower App."""

from math import ceil

import numpy as np
import torch
from flwr.app import MetricRecord


def resolve_device(name: str) -> torch.device:
    """Resolve the requested device in the current server or client process."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name not in {"cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda.")
    if name == "cuda" and not torch.cuda.is_available():
        # Ray workers only see the GPUs allocated to their ClientApp.
        raise RuntimeError(
            "CUDA is unavailable in this process. Run on a GPU allocation and "
            "give simulated clients GPU resources, or set device='cpu'."
        )
    return torch.device(name)


def client_accuracy_metrics(accuracies: list[float]) -> MetricRecord:
    """Report the paper's equally weighted statistics across client holdouts."""
    ordered = np.sort(accuracies)
    tenth = ceil(len(ordered) / 10)
    return MetricRecord(
        {
            "mean": float(ordered.mean()),
            "best-10pct": float(ordered[-tenth:].mean()),
            "worst-10pct": float(ordered[:tenth].mean()),
            "std": float(ordered.std()),
        }
    )
