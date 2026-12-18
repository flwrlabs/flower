"""Flower FedAvg, FedProx and FedAdam for multi-gigabyte VLA updates.

Flower's strategies keep the round loop, node sampling, the FedProx
coefficient and the FedAdam server optimizer. `VLAFedAvg` only changes how
arrays cross the wire: the server keeps an fp32 model, broadcasts it at wire
precision (fp16 by default) and receives each client's update as a delta.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import cast

import numpy as np
import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAdam, FedAvg, FedProx

from decent_vla.support import wire


def _cast(array: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Cast floating arrays to `dtype`; integer buffers keep their own type."""
    return array.astype(dtype) if np.issubdtype(array.dtype, np.floating) else array


class VLAFedAvg(FedAvg):
    """FedAvg over wire-precision broadcasts and client deltas."""

    # Set per run by `make_strategy`: Flower's FedOpt passes a fixed argument
    # list to `super().__init__`, so these cannot be constructor arguments.
    broadcast_dtype: np.dtype = np.dtype(np.float16)
    required_replies: int = 2
    start_round: int = 0
    # The newest round the server has checkpointed (-1: none); clients keep
    # their snapshot of it, which a resumed run restores.
    checkpointed_round: int = -1
    # Names the folder of this run's client snapshots ("" for the flat folder).
    run_token: str = ""
    # The run identity without site-local paths, as JSON; each client checks
    # that it trains the same experiment, partition included.
    run_identity: str = ""
    # Set each round by `configure_train` and `aggregate_train`.
    global_arrays: ArrayRecord
    client_losses: dict[str, float]
    client_samples: dict[str, int]

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Broadcast the global model at wire precision."""
        # Keep the fp32 model: the mean client delta is added to it, not to the
        # rounded copy the clients receive.
        self.global_arrays = arrays
        config["start-round"] = self.start_round
        config["checkpointed-round"] = self.checkpointed_round
        config["run-token"] = self.run_token
        config["run-identity"] = self.run_identity
        if self.broadcast_dtype != np.float32:
            arrays = ArrayRecord(
                {
                    name: Array(_cast(array.numpy(), self.broadcast_dtype))
                    for name, array in arrays.items()
                }
            )
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Add the weighted mean of the client deltas to the fp32 global model."""
        valid, _ = self._check_and_log_replies(replies, is_train=True)
        # A partial average would silently drop a site's tasks from the round.
        if len(valid) < self.required_replies:
            raise RuntimeError(
                f"round {server_round}: "
                f"{len(valid)}/{self.required_replies} usable updates"
            )
        # Clients reply with scalar metrics only.
        metrics = [cast(Mapping[str, float], msg.content["metrics"]) for msg in valid]
        # Two sites given the same partition would train one set of tasks twice
        # and another not at all, with the right number of replies.
        partitions = sorted(int(m["partition-id"]) for m in metrics)
        if len(set(partitions)) != len(partitions):
            raise RuntimeError(
                f"round {server_round}: replies from partitions {partitions}; "
                "every SuperNode needs its own partition-id"
            )
        total = float(sum(m[self.weighted_by_key] for m in metrics))

        # Decode one reply at a time to fp32 before weighting, then drop it: a
        # 3.6B-parameter policy leaves no room for every reply at fp32, and a
        # weighted sum in fp16 underflows small deltas.
        mean_delta: dict[str, np.ndarray] = {}
        for msg, metric in zip(valid, metrics, strict=False):
            weight = float(metric[self.weighted_by_key]) / total
            delta_record = cast(ArrayRecord, msg.content.pop(self.arrayrecord_key))
            for name in list(delta_record):
                array = delta_record.pop(name)
                # NumPy would broadcast a delta of another shape over the parameter.
                reference = self.global_arrays.get(name)
                if reference is not None and tuple(array.shape) != tuple(
                    reference.shape
                ):
                    raise RuntimeError(
                        f"round {server_round}: update of {name!r} has shape "
                        f"{tuple(array.shape)}, "
                        f"the global model {tuple(reference.shape)}"
                    )
                delta = array.numpy().astype(np.float32) * weight
                if name in mean_delta:
                    mean_delta[name] += delta
                else:
                    mean_delta[name] = delta

        if set(mean_delta) != set(self.global_arrays):
            raise RuntimeError("client updates do not match the shared parameter names")
        arrays = ArrayRecord(
            {
                name: Array(
                    (array.numpy() + mean_delta.pop(name)).astype(
                        np.float32, copy=False
                    )
                )
                for name, array in self.global_arrays.items()
            }
        )
        # Kept per client for the training curve; the returned record is the mean.
        self.client_losses = {
            f"c{int(m['partition-id'])}": float(m["loss"]) for m in metrics
        }
        self.client_samples = {
            f"c{int(m['partition-id'])}": int(m[self.weighted_by_key]) for m in metrics
        }
        mean_loss = sum(
            float(m["loss"]) * float(m[self.weighted_by_key]) for m in metrics
        )
        return arrays, MetricRecord({"loss": mean_loss / total})

    def server_optimizer_state(self) -> dict | None:
        """Server optimizer state to checkpoint; FedAvg and FedProx have none."""
        return None

    def load_server_optimizer_state(self, state: dict | None) -> None:
        """Restore `server_optimizer_state` when a run resumes."""


class VLAFedProx(FedProx, VLAFedAvg):
    """Flower's FedProx, which sends `proximal-mu` to the clients each round."""


class VLAFedAdam(FedAdam, VLAFedAvg):
    """Flower's FedAdam applied to the mean client delta."""

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord | None, MetricRecord | None]:
        """Run the server step with the round count of the whole run."""
        # FedAdam derives its bias correction from the round number, which
        # restarts at 1 when a run resumes from a checkpoint.
        arrays, metrics = super().aggregate_train(
            server_round + self.start_round, replies
        )
        if arrays is not None:
            # NumPy 2 promotes the bias-corrected step to fp64; keep the model at fp32.
            arrays = ArrayRecord(
                {
                    name: Array(array.numpy().astype(np.float32, copy=False))
                    for name, array in arrays.items()
                }
            )
        return arrays, metrics

    def server_optimizer_state(self) -> dict | None:
        """First and second moments of the server optimizer, as tensors.

        A checkpoint that holds only tensors loads with `weights_only=True`,
        which the evaluation code uses.
        """
        if self.m_t is None or self.v_t is None:
            return None
        return {
            key: {name: torch.from_numpy(np.asarray(v)) for name, v in moments.items()}
            for key, moments in (("m_t", self.m_t), ("v_t", self.v_t))
        }

    def load_server_optimizer_state(self, state: dict | None) -> None:
        """Restore the moments saved by `server_optimizer_state`."""
        if not state or state.get("m_t") is None:
            raise ValueError("FedAdam resume needs a checkpoint with optimizer state")
        self.m_t, self.v_t = (
            {name: np.asarray(value) for name, value in state[key].items()}
            for key in ("m_t", "v_t")
        )


def make_strategy(cfg, start_round: int) -> VLAFedAvg:
    """Build the strategy a run config names, with every client in every round."""
    clients = cfg.data.num_clients
    common = {
        "fraction_train": 1.0,
        "fraction_evaluate": 0.0,  # policies are evaluated in simulation, offline
        "min_train_nodes": clients,
        "min_available_nodes": clients,
    }
    spec = cfg.fl.strategy
    if spec.name == "fedprox":
        strategy: VLAFedAvg = VLAFedProx(proximal_mu=spec.mu, **common)
    elif spec.name == "fedadam":
        strategy = VLAFedAdam(
            eta=spec.server_lr,
            beta_1=spec.server_betas[0],
            beta_2=spec.server_betas[1],
            tau=spec.server_eps,
            **common,
        )
    else:
        strategy = VLAFedAvg(**common)
    broadcast, _ = wire.resolve(cfg.fl.wire_dtype)
    strategy.broadcast_dtype = np.dtype(str(broadcast).removeprefix("torch."))
    strategy.required_replies = cfg.fl.min_clients or clients
    strategy.start_round = start_round
    # A resumed run continues from the checkpoint of the round before.
    strategy.checkpointed_round = start_round - 1
    return strategy
