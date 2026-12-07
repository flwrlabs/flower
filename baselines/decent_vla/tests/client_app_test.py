"""A run that starts again in a used output folder must train like a first run."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, Context, Message, RecordDict

from decent_vla import client_app, utils
from decent_vla.model import build_backend_factory, partition_for
from decent_vla.recipes import load_config
from decent_vla.utils import (
    client_checkpoints,
    client_state_dir,
    portable_identity,
    run_identity,
)


@pytest.fixture(name="run_config")
def fixture_run_config(tmp_path, monkeypatch):
    """Return the default CPU recipe, writing to a temporary folder."""
    monkeypatch.setattr(client_app, "_resident", None)
    return {
        "policy": "mock",
        "tuning": "fullft",
        "algorithm": "fedavg",
        "smoke": False,
        "num-clients": 2,
        "num-server-rounds": 3,
        "local-steps": 2,
        "batch-size": 0,
        "num-workers": -1,
        "seed": 42,
        "output-dir": str(tmp_path / "run"),
        "config-path": "",
        "persist-client-state": True,
        "resume": True,
    }


def _train(
    run_config,
    run_id,
    server_round,
    partition_id=0,
    token=None,
    start_round=0,
    checkpointed=None,
    server_identity=None,
):
    """Send a client the pretrained model for one round; return its delta."""
    cfg = load_config(run_config)
    factory, backend_cls = build_backend_factory(cfg, torch.device("cpu"))
    if server_identity is None:  # the server's, computed from the same settings
        assignment = partition_for(cfg, backend_cls)[1].assignment_hash()
        server_identity = portable_identity(run_identity(cfg, assignment))
    arrays = ArrayRecord(
        {
            name: Array(value.detach().numpy().astype(np.float16))
            for name, value in factory().get_state("shared").items()
        }
    )
    # By default the server has checkpointed every round, as the CPU recipe does.
    r = start_round + server_round - 1
    config = ConfigRecord(
        {
            "start-round": start_round,
            "server-round": server_round,
            "checkpointed-round": r - 1 if checkpointed is None else checkpointed,
            "run-token": token or f"run{run_id}",
            "run-identity": json.dumps(server_identity),
        }
    )
    message = Message(
        content=RecordDict({"arrays": arrays, "config": config}),
        dst_node_id=1,
        message_type="train",
    )
    context = Context(
        run_id=run_id,
        node_id=1,
        node_config={"partition-id": partition_id, "num-partitions": 2},
        state=RecordDict(),
        run_config=run_config,
    )
    reply = client_app.train(message, context)
    return {name: array.numpy() for name, array in reply.content["arrays"].items()}


def _snapshot_rounds(run_config, run_id=1):
    states = client_state_dir(load_config(run_config).fl.output_dir, f"run{run_id}")
    return [r for r, _ in client_checkpoints(states, "c0")]


def test_a_new_run_in_a_used_folder_trains_like_a_first_run(run_config):
    """Check that a new run ignores the snapshots an earlier run left behind."""
    first = [_train(run_config, run_id=1, server_round=r) for r in (1, 2, 3)]
    assert _snapshot_rounds(run_config) == [1, 2]

    # The same process serves the next run, which starts again in the folder.
    again = _train(run_config, run_id=2, server_round=1)

    assert _snapshot_rounds(run_config, run_id=2) == [0]
    assert _snapshot_rounds(run_config, run_id=1) == []
    for name, delta in first[0].items():
        np.testing.assert_array_equal(again[name], delta)


def test_a_client_kept_in_memory_continues_within_a_run(run_config):
    """Check that the resident client is reused for the next round of a run."""
    _train(run_config, run_id=1, server_round=1)
    resident = client_app._resident  # pylint: disable=protected-access

    _train(run_config, run_id=1, server_round=2)

    assert client_app._resident is resident  # pylint: disable=protected-access
    assert _snapshot_rounds(run_config) == [0, 1]


def test_a_resident_client_behind_the_saved_state_is_rebuilt(run_config):
    """The simulation ran one of the client's rounds on another worker."""
    steps = run_config["local-steps"]
    _train(run_config, run_id=1, server_round=1)
    behind = client_app._resident  # pylint: disable=protected-access

    # Round 2 runs in another worker process, which saves the client's state.
    client_app._resident = None  # pylint: disable=protected-access
    _train(run_config, run_id=1, server_round=2)

    # Round 3 comes back to the first worker, whose copy has not trained round 2.
    client_app._resident = behind  # pylint: disable=protected-access
    assert behind[1].global_step == steps
    _train(run_config, run_id=1, server_round=3)

    resident = client_app._resident  # pylint: disable=protected-access
    assert resident is not behind
    assert resident[1].global_step == 3 * steps
    assert behind[1].global_step == steps


@pytest.mark.parametrize("partition_id", [-1, 2])
def test_partition_id_outside_the_federation_is_rejected(run_config, partition_id):
    """-1 would index the last partition, which another SuperNode also trains."""
    with pytest.raises(
        ValueError, match=rf"partition-id={partition_id} is outside 0..1"
    ):
        _train(run_config, run_id=1, server_round=1, partition_id=partition_id)


def test_a_client_first_seen_after_round_0_does_not_restore_an_earlier_run(
    run_config, monkeypatch
):
    """With `fl.min_clients`, a new run's round 0 may complete without this client."""
    for r in (1, 2, 3):
        _train(run_config, run_id=1, server_round=r)

    def restore(path):
        raise AssertionError(f"restored {path} of the earlier run")

    monkeypatch.setattr(utils, "load_client_state", restore)
    _train(run_config, run_id=2, server_round=3)

    assert _snapshot_rounds(run_config, run_id=2) == [2]
    assert _snapshot_rounds(run_config, run_id=1) == []


def test_a_resumed_launch_does_not_restore_snapshots_of_the_abandoned_rounds(
    run_config, monkeypatch
):
    """Launch 1 checkpointed round 1 and its clients went on to save rounds 2 and 3."""
    for server_round in (1, 2, 3, 4):
        _train(
            run_config, run_id=1, server_round=server_round, token="T", checkpointed=1
        )

    # Launch 2 resumes from the checkpoint of round 1; this client misses round 2.
    restored = []

    def restore(path):
        restored.append(path.name)
        return original(path)

    original = utils.load_client_state
    monkeypatch.setattr(utils, "load_client_state", restore)
    _train(run_config, run_id=2, server_round=2, token="T", start_round=2)

    assert restored == ["c0_round_0001.pt"]


def test_a_client_that_trains_another_experiment_than_the_server_stops(run_config):
    """Its site's run YAML, data or held-out list differs from the server's."""
    cfg = load_config(run_config)
    _, backend_cls = build_backend_factory(cfg, torch.device("cpu"))
    server = portable_identity(
        run_identity(cfg, partition_for(cfg, backend_cls)[1].assignment_hash())
    )
    server["fl"]["local_steps"] += 1
    server["partition"] = "another"

    with pytest.raises(ValueError, match="fl.local_steps, partition"):
        _train(run_config, run_id=1, server_round=1, server_identity=server)


def test_absolute_paths_are_left_out_of_the_identity_clients_check():
    """Check that site-local absolute paths are dropped from the identity."""
    identity = {
        "data": {"held_out": "/site-a/held_out.json", "repo_id": "org/libero"},
        "extra": {"dataset_paths": ["/site-a/goal", "/site-a/spatial"]},
        "files": {"data.held_out": "abc"},
    }

    assert portable_identity(identity) == {
        "data": {"repo_id": "org/libero"},
        "extra": {},
        "files": {"data.held_out": "abc"},
    }


def test_a_local_model_snapshot_is_compared_by_its_files(tmp_path):
    """Sites keep the same model in folders of their own."""
    for site in ("a", "b", "c"):
        (tmp_path / site).mkdir()
        (tmp_path / site / "config.json").write_text("{}")
        (tmp_path / site / "model.safetensors").write_bytes(b"0" * 8)
    (tmp_path / "c" / "model.safetensors").write_bytes(b"0" * 9)

    def identity(site):
        return portable_identity(
            {"backend": {"pretrained_path": str(tmp_path / site), "lr": 1}}
        )

    assert identity("a") == identity("b")
    assert identity("a") != identity("c")


def test_snapshots_of_the_same_size_but_other_weights_differ(tmp_path):
    """Check that model snapshots are compared by content, not size."""
    for site, weight in (("a", b"0"), ("b", b"1")):
        (tmp_path / site).mkdir()
        (tmp_path / site / "model.safetensors").write_bytes(weight * 8)

    a = portable_identity({"pretrained_path": str(tmp_path / "a")})
    b = portable_identity({"pretrained_path": str(tmp_path / "b")})

    assert a != b


def test_a_hugging_face_cache_snapshot_matches_a_plain_copy(tmp_path):
    """The cache links each file to a blob; a site may hold a copy instead."""
    (tmp_path / "cache" / "blobs").mkdir(parents=True)
    (tmp_path / "cache" / "blobs" / ("ab" * 32)).write_bytes(b"weights")
    (tmp_path / "cache" / "snapshot").mkdir()
    (tmp_path / "cache" / "snapshot" / "model.safetensors").symlink_to(
        tmp_path / "cache" / "blobs" / ("ab" * 32)
    )
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy" / "model.safetensors").write_bytes(b"weights")

    def fingerprint(folder):
        return portable_identity({"pretrained_path": str(tmp_path / folder)})

    assert fingerprint("cache/snapshot") == fingerprint("copy")
