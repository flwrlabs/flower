"""Fixtures shared by the tests that build Flower messages."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def task_identity(monkeypatch):
    """Set the task identity that recent Flower releases stamp on each message."""
    try:
        from flwr.supercore.task_identity import TaskIdentity
    except ImportError:  # flwr 1.30, the release the GR00T environment uses
        return
    for name, value in (("_task_id", 1), ("_run_id", 2), ("_node_id", 3)):
        monkeypatch.setattr(TaskIdentity, name, value)
