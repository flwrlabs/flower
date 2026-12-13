"""swarmsense: A Flower Baseline.

Helpers shared by the ClientApp and ServerApp: reading the run config, choosing
the Byzantine nodes, and the Gaussian differential-privacy mechanism.
"""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch


def dataset_config(run_config: dict[str, Any]) -> dict[str, Any]:
    """Collect the `dataset.*` keys of the run config into one dict."""
    return {
        k.split(".", 1)[1]: v for k, v in run_config.items() if k.startswith("dataset.")
    }


def byzantine_ids(num_partitions: int, fraction: float, seed: int) -> set[int]:
    """Return the node ids that act as Byzantine (model-poisoning) attackers."""
    k = int(fraction * num_partitions)
    rng = np.random.default_rng(seed + 7)
    return {int(i) for i in rng.choice(num_partitions, k, replace=False)}


def gaussian_dp(
    update: dict[str, torch.Tensor],
    clip: float,
    epsilon: float,
    delta: float,
    num_examples: int,
) -> dict[str, torch.Tensor]:
    """Clip a model update and add Gaussian noise (Section III-D of the paper).

    The update is clipped to L2 norm `clip`. Noise has standard deviation
    sigma = sqrt(2 ln(1.25 / delta)) * sensitivity / epsilon, with sensitivity
    2 * clip / num_examples; the paper states a global sensitivity without its
    value, so this choice is documented in the README.
    """
    floats = {k: v for k, v in update.items() if v.is_floating_point()}
    norm = math.sqrt(sum(float((v**2).sum()) for v in floats.values()))
    scale = min(1.0, clip / (norm + 1e-12))
    sigma = math.sqrt(2 * math.log(1.25 / delta)) * (2 * clip / num_examples) / epsilon
    out = dict(update)
    for k, v in floats.items():
        out[k] = v * scale + torch.randn_like(v) * sigma
    return out


def save_history(history: list[dict[str, Any]], path: Path) -> None:
    """Write the per-round evaluation history as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=1))
