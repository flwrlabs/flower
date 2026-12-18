"""Policy/benchmark construction and deterministic site partitioning."""

# Backends are imported on demand: each pulls in its own heavy, optional
# policy library (LeRobot or Isaac-GR00T).
# pylint: disable=import-outside-toplevel

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from decent_vla.config import RunConfig
    from decent_vla.dataset import PartitionManifest


def build_backend_factory(cfg: RunConfig, device: torch.device):
    """Return a zero-argument backend builder and the backend class it builds."""
    backend_cls: Any
    if cfg.backend.name == "mock":
        from decent_vla.adapters._mock.backend import MockBackend

        backend_cls = MockBackend
    elif cfg.backend.name == "lerobot":
        from decent_vla.adapters.lerobot.backend import LeRobotBackend

        backend_cls = LeRobotBackend
    elif cfg.backend.name == "groot":
        from decent_vla.adapters.groot.backend import GrootBackend

        backend_cls = GrootBackend
    else:
        raise ValueError(f"Unknown backend: {cfg.backend.name}")

    def factory():
        # Only the LeRobot backend reads the data section at construction.
        kwargs = {"data_cfg": cfg.data} if cfg.backend.name == "lerobot" else {}
        return backend_cls.from_config(cfg.backend, device, **kwargs)

    return factory, backend_cls


def resolve_device(device_str: str) -> torch.device:
    """Map a device string to a torch device; `auto` picks CUDA when available."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def partition_for(
    cfg: RunConfig, backend_cls
) -> tuple[list[list[int]], PartitionManifest]:
    """Build deterministic partitions from episode metadata or assigned repos."""
    if cfg.data.partitioning == "explicit_repos":
        from decent_vla.dataset import PartitionManifest

        repos = cfg.data.client_repo_ids
        if not repos:
            raise ValueError(
                "partitioning='explicit_repos' requires data.client_repo_ids "
                "(a non-empty list of per-client repo lists)"
            )
        chunks = [[i] for i in range(len(repos))]
        manifest = PartitionManifest(
            scheme="explicit_repos",
            num_clients=len(repos),
            seed=cfg.data.seed,
            dataset_repo_id=None,
            dataset_revision=None,
            held_out_task_indices=[],
            held_out_task_names=[],
            clients={f"c{i}": {"repo_ids": list(repos[i])} for i in range(len(repos))},
            total_episodes=0,
        )
        return chunks, manifest

    from decent_vla.dataset import load_heldout_json, partition_episodes

    episodes = backend_cls.list_episodes(cfg.data)
    held = load_heldout_json(cfg.data.held_out) if cfg.data.held_out else None
    return partition_episodes(
        episodes,
        scheme=cfg.data.partitioning,
        num_clients=cfg.data.num_clients,
        seed=cfg.data.seed,
        held_out=held,
        dataset_repo_id=cfg.data.repo_id,
        dataset_revision=None,
        client_task_indices=cfg.data.client_task_indices,
    )
