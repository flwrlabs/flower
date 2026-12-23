"""Launcher for the dynamic topology example."""

from __future__ import annotations

from flwr.decentralized.superdnode.cli.flower_super_dnode import run as run_super_dnode


def deploy_dynamic() -> None:
    """Run the dynamic topology example from the example directory."""
    run_super_dnode(
        [
            "--execution-mode",
            "deploy",
            "--config",
            "configs/deploy_dynamic.yaml",
            "--nodeapps-pyproject",
            "pyproject.toml",
            "--port",
            "9100",
            "--node-data-config-json",
            '{"partition-id": 0, "num-partitions": 1}',
        ]
    )
