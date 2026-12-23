"""Launcher for the static graph and sampling simulation example."""

from __future__ import annotations

from flwr.decentralized.superdnode.cli.flower_super_dnode import run as run_super_dnode


def simulation_static_graph_sampling() -> None:
    """Run the static graph and sampling simulation example from the example directory."""
    run_super_dnode(
        [
            "--execution-mode",
            "simulation",
            "--sim-config",
            "configs/simulation_static_graph_sampling.yaml",
            "--network-config-mode",
            "csr",
            "--enable-sampling",
            "--nodeapps-pyproject",
            "pyproject.toml",
        ]
    )
