"""Launcher for the dynamic graph simulation example."""

from __future__ import annotations

from flwr.decentralized.superdnode.cli.flower_super_dnode import run as run_super_dnode


def simulation_dynamic_graph() -> None:
    """Run the dynamic graph simulation example from the example directory."""
    run_super_dnode(
        [
            "--execution-mode",
            "simulation",
            "--sim-config",
            "configs/simulation_dynamic_graph.yaml",
            "--nodeapps-pyproject",
            "pyproject.toml",
        ]
    )
