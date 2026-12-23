"""Convenience launcher for the PyTorch simulation example."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from flwr.decentralized.superdnode.cli.flower_super_dnode import run as run_super_dnode

DEFAULT_ARGS = [
    "--nb-nodes=20",
    "--max-sim-time=250",
    "--sim-timeout=120",
    "--time-step-ms=100",
    "--base-latency-ms=30",
    "--jitter-factor=0.05",
]


def main() -> None:
    """Run Flower Super DNode in simulation mode with local defaults."""
    user_args = sys.argv[1:]

    # Super DNode treats every flag it receives as an override of the config file, so
    # the example defaults must not be forwarded when the user provides such a file.
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--sim-config")
    args, _ = parser.parse_known_args(user_args)
    default_args = [] if args.sim_config else DEFAULT_ARGS

    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"

    # User flags come last so that they take precedence over the defaults.
    run_super_dnode(
        [
            "--execution-mode",
            "simulation",
            "--nodeapps-pyproject",
            str(pyproject_path),
            *default_args,
            *user_args,
        ]
    )


if __name__ == "__main__":
    main()
