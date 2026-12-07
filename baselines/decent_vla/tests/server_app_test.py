"""A run resumed with fewer rounds than its checkpoint has completed must not start."""

from __future__ import annotations

import pytest
import torch
import yaml
from flwr.app import Context, RecordDict

from decent_vla import server_app
from decent_vla.model import build_backend_factory, partition_for
from decent_vla.recipes import load_config
from decent_vla.utils import run_identity


class _Grid:
    """A run that starts asks the grid for nodes; these tests must not get there."""

    def __getattr__(self, name):
        raise AssertionError(f"the run started (Grid.{name})")


def _context(tmp_path, rounds):
    run_config = {
        "policy": "mock",
        "tuning": "fullft",
        "algorithm": "fedavg",
        "smoke": False,
        "num-clients": 2,
        "num-server-rounds": rounds,
        "local-steps": 2,
        "batch-size": 0,
        "num-workers": -1,
        "seed": 42,
        "output-dir": str(tmp_path / "run"),
        "config-path": "",
        "persist-client-state": True,
        "resume": True,
    }
    return Context(
        run_id=1, node_id=0, node_config={}, state=RecordDict(), run_config=run_config
    )


@pytest.fixture(name="checkpointed")
def fixture_checkpointed(tmp_path):
    """Create an output folder whose run has completed 4 rounds."""
    cfg = load_config(_context(tmp_path, 4).run_config)
    _, backend_cls = build_backend_factory(cfg, torch.device("cpu"))
    _, manifest = partition_for(cfg, backend_cls)
    identity = run_identity(cfg, manifest.assignment_hash())
    ckpts = tmp_path / "run" / "checkpoints"
    ckpts.mkdir(parents=True)
    blob = {"state": {}, "round": 3, "optimizer": None, "identity": identity}
    torch.save(blob, ckpts / "server_round_0004.pt")
    return tmp_path


def test_fewer_rounds_than_the_checkpoint_has_completed_are_rejected(checkpointed):
    """Check that a resume with fewer rounds than completed raises."""
    with pytest.raises(ValueError, match="has completed 4 rounds, more than the 3"):
        server_app.main(_Grid(), _context(checkpointed, 3))

    assert not (checkpointed / "run" / "config.json").exists()
    # The earlier run's run.yaml, which evaluation reads, is left as it was.
    run_yaml = yaml.safe_load((checkpointed / "run" / "run.yaml").read_text())
    assert run_yaml["fl"]["num_rounds"] == 4


def test_a_completed_run_ends_without_training_again(checkpointed):
    """Check that resuming a completed run returns without training."""
    server_app.main(_Grid(), _context(checkpointed, 4))

    assert not (checkpointed / "run" / "config.json").exists()


def test_a_completed_resume_restores_a_missing_final_checkpoint(checkpointed):
    """The run stopped after its last numbered checkpoint, before the final copy."""
    server_app.main(_Grid(), _context(checkpointed, 4))

    final = checkpointed / "run" / "checkpoints" / "server_round_final.pt"
    assert torch.load(final, weights_only=False)["round"] == 3
