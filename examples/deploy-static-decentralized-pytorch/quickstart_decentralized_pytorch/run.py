"""Launcher for the static topology example."""

from __future__ import annotations

from flwr.decentralized.superdnode.cli.flower_super_dnode import run as run_super_dnode


def deploy_static() -> None:
    """Run the static topology example from the example directory."""
    run_super_dnode(
        [
            "--execution-mode",
            "deploy",
            "--config",
            "configs/deploy_static.yaml",
            "--nodeapps-pyproject",
            "pyproject.toml",
            "--node-name",
            "node_1",
            "--node-data-config-json",
            '{"partition-id": 0, "num-partitions": 4}',
        ]
    )
