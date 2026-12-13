"""swarmsense: A Flower Baseline.

Helpers shared by the ClientApp and ServerApp: reading the run config, choosing
the Byzantine nodes, seeding local training, and saving the evaluation history.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np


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


def client_seed(seed: int, partition_id: int, server_round: int) -> int:
    """Seed for one node's minibatch order in one round."""
    state = np.random.SeedSequence([seed, partition_id, server_round]).generate_state(1)
    return int(state[0])


def save_history(history: list[dict[str, Any]], path: Path) -> None:
    """Write the per-round evaluation history as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=1))
