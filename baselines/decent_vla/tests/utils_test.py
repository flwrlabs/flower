"""A run that starts again in a used output folder must not inherit earlier state."""

from __future__ import annotations

import pytest
import torch

from decent_vla.adapters._mock.backend import MockBackend
from decent_vla.config import BackendConfig, DataConfig, OptimConfig, build_run_config
from decent_vla.support.client_state import build_client_state
from decent_vla.utils import (
    changed_settings,
    check_checkpoint_identity,
    client_checkpoints,
    client_state_dir,
    discard_abandoned,
    latest_server_checkpoint,
    mark_launch,
    remove_other_runs,
    remove_server_checkpoints,
    run_identity,
    save_client_state,
)


def _client(cid="c0"):
    return build_client_state(
        cid,
        lambda: MockBackend.from_config(
            BackendConfig(name="mock"), torch.device("cpu")
        ),
        DataConfig(batch_size=8),
        OptimConfig(name="adamw", lr=1e-2),
        None,
        local_steps=1,
    )


def test_snapshots_of_later_rounds_do_not_outrank_the_round_just_saved(tmp_path):
    """Check that rounds after the saved one are removed first.

    Snapshots are kept by highest round.
    """
    state = _client()
    for stale_round in (98, 99):
        save_client_state(tmp_path, state, stale_round, keep=2)

    save_client_state(tmp_path, state, 0, keep=2)

    assert [r for r, _ in client_checkpoints(tmp_path, "c0")] == [0]


def test_each_run_keeps_its_snapshots_in_its_own_folder(tmp_path):
    """Check that removing other runs leaves only this run's snapshots."""
    state, other = _client(), _client("c1")
    for stale_round in (98, 99):
        save_client_state(client_state_dir(tmp_path, "old"), state, stale_round, keep=2)
    save_client_state(client_state_dir(tmp_path, "old"), other, 99, keep=2)

    new = client_state_dir(tmp_path, "new")
    save_client_state(new, state, 0, keep=2)
    assert remove_other_runs(tmp_path, "new", "c0") == 2

    assert [r for r, _ in client_checkpoints(new, "c0")] == [0]
    assert client_checkpoints(client_state_dir(tmp_path, "old"), "c0") == []
    # Each client removes only its own snapshots.
    old_c1 = client_checkpoints(client_state_dir(tmp_path, "old"), "c1")
    assert [r for r, _ in old_c1] == [99]


def test_removing_other_runs_from_a_missing_folder_is_a_no_op(tmp_path):
    """Check that removing other runs from a missing folder removes nothing."""
    assert remove_other_runs(tmp_path, "new", "c0") == 0


def test_removed_server_checkpoints_cannot_be_resumed(tmp_path):
    """Check that deleted server checkpoints are not chosen for resume."""
    for name in (
        "server_round_0090.pt",
        "server_round_0100.pt",
        "server_round_final.pt",
    ):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "notes.txt").write_text("kept")
    assert latest_server_checkpoint(tmp_path).name == "server_round_0100.pt"

    assert remove_server_checkpoints(tmp_path) == 3

    assert latest_server_checkpoint(tmp_path) is None
    assert [p.name for p in tmp_path.iterdir()] == ["notes.txt"]


def _checkpointed(r, every=10):
    """Return the newest round checkpointed before round r when saving every `every`."""
    return max((x for x in range(r) if (x + 1) % every == 0), default=-1)


def _rounds(tmp_path):
    return [r for r, _ in client_checkpoints(tmp_path, "c0")]


def test_snapshot_of_the_newest_server_checkpoint_is_retained(tmp_path):
    """Check snapshots when the server saves every 10 rounds and the run resumes.

    A resumed run restarts after its newest save.
    """
    state = _client()
    for r in range(14):
        save_client_state(
            tmp_path, state, r, keep=2, checkpointed_round=_checkpointed(r)
        )
    assert _rounds(tmp_path) == [9, 12, 13]

    # A run resumed from the checkpoint of round 9 restores that round's client state.
    state.global_step = 123
    save_client_state(tmp_path, state, 9, keep=3, checkpointed_round=8)
    resumed = build_client_state(
        "c0",
        lambda: MockBackend.from_config(
            BackendConfig(name="mock"), torch.device("cpu")
        ),
        DataConfig(batch_size=8),
        OptimConfig(name="adamw", lr=1e-2),
        None,
        start_round=10,
        local_steps=1,
        client_ckpt_dir=tmp_path,
    )
    assert resumed.global_step == 123

    # Round 19 is not checkpointed by the server until its clients have replied.
    for r in range(10, 20):
        save_client_state(
            tmp_path, state, r, keep=2, checkpointed_round=_checkpointed(r)
        )
    assert _rounds(tmp_path) == [9, 18, 19]
    save_client_state(tmp_path, state, 20, keep=2, checkpointed_round=19)
    assert _rounds(tmp_path) == [19, 20]


def test_snapshots_of_later_rounds_are_removed_when_a_run_resumes(tmp_path):
    """Check a resume after round 9 was checkpointed and clients saved round 13."""
    state = _client()
    for r in range(14):
        save_client_state(
            tmp_path, state, r, keep=2, checkpointed_round=_checkpointed(r)
        )

    # The resumed run repeats round 10; its snapshot must not lose to rounds 12 and 13.
    save_client_state(tmp_path, state, 10, keep=2, checkpointed_round=9)
    assert _rounds(tmp_path) == [9, 10]

    save_client_state(tmp_path, state, 11, keep=2, checkpointed_round=9)
    assert _rounds(tmp_path) == [9, 10, 11]


def test_client_that_missed_the_checkpointed_round_keeps_its_previous_snapshot(
    tmp_path,
):
    """With `fl.min_clients`, round 9 completed without this client."""
    state = _client()
    for r in range(9):
        save_client_state(tmp_path, state, r, keep=2, checkpointed_round=-1)

    for r in (10, 11):
        save_client_state(tmp_path, state, r, keep=2, checkpointed_round=9)

    # A resume from round 9 restores this client's round-8 state.
    assert _rounds(tmp_path) == [8, 10, 11]


def _run(**changes):
    raw = {
        "name": "run",
        "seed": 42,
        "backend": {"name": "mock"},
        "data": {"num_clients": 2, "num_workers": 0},
        "fl": {"num_rounds": 2, "local_steps": 2, "save_every_n_rounds": 1},
    }
    for path, value in changes.items():
        *parents, key = path.split("__")
        holder = raw
        for parent in parents:
            holder = holder[parent]
        holder[key] = value
    return build_run_config(raw, "test")


def test_a_run_can_be_extended_or_moved_to_other_hardware_and_resumed():
    """Check that rounds, save interval and workers may change on resume."""
    saved = run_identity(_run())
    longer = _run(fl__num_rounds=9, fl__save_every_n_rounds=5, data__num_workers=8)

    assert changed_settings(saved, run_identity(longer)) == []


def test_a_checkpoint_of_other_settings_is_not_resumed(tmp_path):
    """Check that changed training settings are reported on resume."""
    torch.save({"identity": run_identity(_run())}, tmp_path / "server_round_0001.pt")
    saved = torch.load(tmp_path / "server_round_0001.pt", weights_only=True)["identity"]

    other = run_identity(_run(seed=43, fl__local_steps=3, data__num_clients=3))

    assert changed_settings(saved, other) == [
        "data.num_clients",
        "fl.local_steps",
        "seed",
    ]


def test_resumed_snapshot_is_kept_until_the_server_checkpoints_again(tmp_path):
    """Check a resume from round 9 with a new save interval of 20.

    Round 19 is then the next checkpoint.
    """
    state = _client()
    for r in range(10):
        save_client_state(
            tmp_path, state, r, keep=2, checkpointed_round=_checkpointed(r)
        )

    for r in range(10, 20):
        save_client_state(tmp_path, state, r, keep=2, checkpointed_round=9)
    assert _rounds(tmp_path) == [9, 18, 19]

    # Once round 19 is checkpointed, the snapshot of round 9 is not needed.
    for r in (20, 21):
        save_client_state(tmp_path, state, r, keep=2, checkpointed_round=19)
    assert _rounds(tmp_path) == [19, 20, 21]


def test_partition_and_client_state_persistence_belong_to_the_identity():
    """Check that partition, persistence and min_clients are in the identity."""
    saved = run_identity(_run(), "partition-a")

    assert changed_settings(saved, run_identity(_run(), "partition-b")) == ["partition"]
    assert changed_settings(
        saved, run_identity(_run(fl__persist_client_state=True), "partition-a")
    ) == ["fl.persist_client_state"]
    assert changed_settings(
        saved, run_identity(_run(fl__min_clients=1), "partition-a")
    ) == ["fl.min_clients"]


def test_editing_a_named_file_in_place_changes_the_identity(tmp_path):
    """Check that editing a referenced file in place changes the identity."""
    held_out = tmp_path / "held_out.json"
    held_out.write_text('{"tasks": []}')
    before = run_identity(_run(data__held_out=str(held_out)))

    held_out.write_text('{"tasks": [{"suite": "libero_goal"}]}')
    after = run_identity(_run(data__held_out=str(held_out)))

    assert changed_settings(before, after) == ["files.data.held_out"]


def test_each_launch_discards_the_rounds_an_earlier_launch_left_after_its_start(
    tmp_path,
):
    """Two launches in a row resume from the same checkpoint, of round 9."""
    state = _client()
    for r in range(9, 13):
        save_client_state(tmp_path, state, r)
    mark_launch(tmp_path, "c0", "launch-1")

    assert discard_abandoned(tmp_path, "c0", "launch-2", 10) == 3
    save_client_state(tmp_path, state, 10)
    mark_launch(tmp_path, "c0", "launch-2")
    # Within one launch nothing is discarded.
    assert discard_abandoned(tmp_path, "c0", "launch-2", 10) == 0

    assert discard_abandoned(tmp_path, "c0", "launch-3", 10) == 1
    assert _rounds(tmp_path) == [9]


def test_replacing_a_local_model_snapshot_in_place_changes_the_identity(tmp_path):
    """Check that a resume notices other weights under the same snapshot path."""
    (tmp_path / "model.safetensors").write_bytes(b"0" * 8)
    before = run_identity(_run(backend__pretrained_path=str(tmp_path)))

    (tmp_path / "model.safetensors").write_bytes(b"1" * 8)
    after = run_identity(_run(backend__pretrained_path=str(tmp_path)))

    assert changed_settings(before, after) == ["files.backend.pretrained_path"]


def test_evaluation_rejects_a_run_yaml_of_another_run(tmp_path):
    """Check that a checkpoint is evaluated only with its own run's settings."""
    ckpt = tmp_path / "server_round_0002.pt"
    torch.save({"state": {}, "round": 1, "identity": run_identity(_run())}, ckpt)

    with pytest.raises(ValueError, match=r"other settings than run.yaml \(seed\)"):
        check_checkpoint_identity(_run(seed=43), ckpt, "run.yaml")

    # Another machine's paths and evaluation-only settings may differ.
    check_checkpoint_identity(
        _run(fl__output_dir="/elsewhere/run", backend__extra={"eval_replan_steps": 8}),
        ckpt,
        "run.yaml",
    )
