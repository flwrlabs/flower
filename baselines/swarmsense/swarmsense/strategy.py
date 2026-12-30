"""swarmsense: A Flower Baseline.

Hierarchical, trust-weighted aggregation (Section III of the paper). Nodes are
grouped into clusters. Inside each cluster, model updates are weighted by a
pheromone-scaled agreement score passed through a softmax, and each node's
pheromone decays at rate rho. The global model is the mean of the cluster models.
"""

from collections.abc import Iterable
from typing import cast

import numpy as np
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg


class SwarmSense(FedAvg):
    """FedAvg with pheromone x agreement weighted cluster aggregation.

    Parameters
    ----------
    cluster_size : int
        Number of nodes per cluster; node `i` belongs to cluster `i // cluster_size`.
    rho : float
        Pheromone decay rate.
    beta : float
        Pheromone reinforcement per unit of positive agreement.
    temperature : float
        Softmax temperature applied to pheromone x agreement.
    **kwargs
        Passed to `FedAvg`.
    """

    def __init__(
        self,
        cluster_size: int = 10,
        rho: float = 0.1,
        beta: float = 1.0,
        temperature: float = 5.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.cluster_size = cluster_size
        self.rho = rho
        self.beta = beta
        self.temperature = temperature
        self.pheromone: dict[int, float] = {}
        self.current: dict[str, np.ndarray] = {}

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Remember the global model so updates can be computed on aggregation."""
        self.current = {k: v.numpy() for k, v in arrays.items()}
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Aggregate node models cluster by cluster, then across clusters."""
        valid = [msg for msg in replies if not msg.has_error()]
        if not valid:
            return None, None
        keys = list(self.current)
        floats = [k for k in keys if self.current[k].dtype.kind == "f"]

        # Group replies by cluster and flatten each node's update.
        clusters: dict[int, list[tuple[int, dict[str, np.ndarray], np.ndarray]]] = {}
        for msg in valid:
            pid = cast(int, msg.content.metric_records["metrics"]["partition-id"])
            arrays = msg.content.array_records["arrays"]
            state = {k: v.numpy() for k, v in arrays.items()}
            upd = np.concatenate([(state[k] - self.current[k]).ravel() for k in floats])
            clusters.setdefault(pid // self.cluster_size, []).append((pid, state, upd))

        cluster_models = []
        for members in clusters.values():
            # Cosine agreement of each update with the cluster's coordinate-wise
            # median update, which a minority of attackers cannot pull away.
            updates = np.stack([m[2] for m in members])
            ref = np.median(updates, axis=0)
            agree = (updates @ ref) / (
                np.linalg.norm(updates, axis=1) * np.linalg.norm(ref) + 1e-12
            )
            # Pheromone-scaled softmax gives the intra-cluster weights.
            tau = np.array([self.pheromone.get(m[0], 1.0) for m in members])
            logits = tau * agree * self.temperature
            weights = np.exp(logits - logits.max())
            weights /= weights.sum()
            # Pheromone decays and is reinforced by positive agreement.
            for (pid, _, _), score in zip(members, agree, strict=False):
                old = self.pheromone.get(pid, 1.0)
                self.pheromone[pid] = (1 - self.rho) * old + self.beta * max(score, 0.0)
            cluster_models.append(
                {
                    k: (
                        sum(w * m[1][k] for w, m in zip(weights, members, strict=False))
                        if k in floats
                        else members[0][1][k]
                    )
                    for k in keys
                }
            )

        # Global model: plain mean of the cluster models.
        new = {
            k: (
                np.mean([cm[k] for cm in cluster_models], axis=0).astype(
                    self.current[k].dtype
                )
                if k in floats
                else cluster_models[0][k]
            )
            for k in keys
        }
        losses = [
            cast(float, m.content.metric_records["metrics"]["train-loss"])
            for m in valid
        ]
        record = ArrayRecord(array_dict={k: Array(v) for k, v in new.items()})
        return record, MetricRecord({"train-loss": float(np.mean(losses))})
