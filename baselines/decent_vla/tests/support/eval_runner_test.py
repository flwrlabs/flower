"""The evaluation cache key.

It must follow the repositories that set a policy's normalization statistics.
"""

from __future__ import annotations

import dataclasses
import json
import time

import pytest

from decent_vla import libero, utils
from decent_vla.config import (
    BackendConfig,
    BenchmarkConfig,
    DataConfig,
    EvalConfig,
    RunConfig,
)
from decent_vla.support import eval_runner
from decent_vla.support.eval_runner import _eval_config_hash
from decent_vla.support.results import (
    BenchmarkResult,
    BenchmarkSuiteResult,
    TaskResult,
    config_hash,
    now_iso,
)


def _cfg(client_repo_ids=None):
    return RunConfig(
        name="run",
        backend=BackendConfig(name="lerobot"),
        data=DataConfig(client_repo_ids=client_repo_ids),
        eval=EvalConfig(),
    )


def test_client_repo_ids_change_the_key():
    """Check that each client_repo_ids assignment gives its own cache key."""
    assignments = (None, [["org/a"]], [["org/b"]], [["org/a"], ["org/b"]])

    assert len(
        {_eval_config_hash(_cfg(assignment)) for assignment in assignments}
    ) == len(assignments)


def test_same_client_repo_ids_give_the_same_key():
    """Check that equal client_repo_ids give equal cache keys."""
    assert _eval_config_hash(_cfg([["org/a"]])) == _eval_config_hash(_cfg([["org/a"]]))


def test_runs_without_client_repo_ids_keep_their_key():
    """Check that runs without client_repo_ids keep their earlier key."""
    # The payload written before client_repo_ids joined the key, so that existing
    # caches stay valid.
    cfg = _cfg()
    evaluation = dataclasses.asdict(cfg.eval)
    del (
        evaluation["output_dir"],
        evaluation["personalized"],
        evaluation["benchmark"]["suites"],
    )
    key = {"backend": dataclasses.asdict(cfg.backend), "eval": evaluation}
    payload = json.dumps(key, sort_keys=True, separators=(",", ":"), default=str)

    assert _eval_config_hash(cfg) == config_hash(payload)


class _Backend:
    name = "fake"

    def build_policy(self):
        return object()


class _Benchmark:
    """Counts the suites it rolls out; every episode succeeds."""

    name = "libero"

    def __init__(self):
        self.evaluated = []

    def evaluate(self, policy, suites, n_episodes_per_task, seed):
        self.evaluated += suites
        task = TaskResult(
            task_id=0, task_name="t", n_episodes=1, n_success=1, success_rate=1.0
        )
        suite = BenchmarkSuiteResult(
            n_episodes=1, n_success=1, success_rate=1.0, per_task=[task]
        )
        return BenchmarkResult(suites={suites[0]: suite})


def test_cached_suites_are_evaluated_again_after_a_rollout_change(
    tmp_path, monkeypatch
):
    """Check that a new rollout revision invalidates cached suites."""
    benchmark = _Benchmark()
    monkeypatch.setattr(
        eval_runner.LIBEROBenchmark, "from_config", lambda cfg: benchmark
    )
    cfg = RunConfig(
        name="run",
        device="cpu",
        backend=BackendConfig(name="mock"),
        data=DataConfig(),
        eval=EvalConfig(
            benchmark=BenchmarkConfig(suites=["libero_goal"]),
            output_dir=str(tmp_path / "eval"),
        ),
    )

    def evaluate():
        eval_runner.run_eval(
            cfg, _Backend(), None, tmp_path, now_iso(), time.time(), {}
        )

    evaluate()
    evaluate()
    assert benchmark.evaluated == ["libero_goal"]  # the second run used the cache

    monkeypatch.setattr(libero, "ROLLOUT_REVISION", libero.ROLLOUT_REVISION + 1)
    evaluate()
    assert benchmark.evaluated == ["libero_goal", "libero_goal"]


def test_wrong_held_out_list_fails_before_any_rollout(tmp_path, monkeypatch):
    """Check that a wrong held-out list raises before any rollout."""
    benchmark = _Benchmark()
    monkeypatch.setattr(
        eval_runner.LIBEROBenchmark, "from_config", lambda cfg: benchmark
    )
    held_out = tmp_path / "held_out.json"
    task = {
        "suite": "libero_gaol",
        "dataset_task_index": 13,
        "eval_task_id": 3,
        "task_name": "t",
    }
    held_out.write_text(json.dumps({"tasks": [task]}))
    cfg = RunConfig(
        name="run",
        device="cpu",
        backend=BackendConfig(name="mock"),
        data=DataConfig(held_out=str(held_out)),
        eval=EvalConfig(output_dir=str(tmp_path / "eval")),
    )

    with pytest.raises(ValueError, match="names suite 'libero_gaol'"):
        eval_runner.run_eval(
            cfg, _Backend(), None, tmp_path, now_iso(), time.time(), {}
        )
    assert benchmark.evaluated == []


def test_effective_horizon_is_read_from_either_kind_of_policy():
    """Check that the horizon is read from LeRobot and GR00T policies."""

    class _Config:
        n_action_steps = 10

    class _LeRobotPolicy:
        config = _Config()

    class _GrootPolicy:
        replan_steps = 16

    assert eval_runner.effective_action_horizon(_LeRobotPolicy()) == 10
    assert eval_runner.effective_action_horizon(_GrootPolicy()) == 16
    assert eval_runner.effective_action_horizon(object()) is None


def test_action_horizon_beyond_the_chunk_is_rejected():
    """Check that a horizon longer than the action chunk raises."""

    class _Config:
        n_action_steps = 50
        chunk_size = 50

    class _Policy:
        config = _Config()

    with pytest.raises(ValueError, match="outside 1..50"):
        eval_runner.apply_action_horizon(_Policy(), 51)
    assert eval_runner.apply_action_horizon(_Policy(), 10) == (50, 10)


def test_held_out_list_edited_after_training_is_rejected(tmp_path, monkeypatch):
    """Check that a held-out list edited after training raises."""
    benchmark = _Benchmark()
    monkeypatch.setattr(
        eval_runner.LIBEROBenchmark, "from_config", lambda cfg: benchmark
    )
    task = {
        "suite": "libero_goal",
        "dataset_task_index": 13,
        "eval_task_id": 3,
        "task_name": "t",
    }
    held_out = tmp_path / "held_out.json"
    held_out.write_text(json.dumps({"tasks": [task]}))
    identity = {"files": {"data.held_out": utils.file_digest(str(held_out))}}
    (tmp_path / "run_identity.json").write_text(json.dumps(identity))
    held_out.write_text(json.dumps({"tasks": [{**task, "eval_task_id": 4}]}))
    cfg = RunConfig(
        name="run",
        device="cpu",
        backend=BackendConfig(name="mock"),
        data=DataConfig(held_out=str(held_out)),
        eval=EvalConfig(output_dir=str(tmp_path / "eval")),
    )

    with pytest.raises(ValueError, match="differs from the one the run"):
        eval_runner.run_eval(
            cfg, _Backend(), None, tmp_path, now_iso(), time.time(), {}
        )
    assert benchmark.evaluated == []


def test_held_out_list_missing_at_evaluation_is_rejected(tmp_path, monkeypatch):
    """The run was trained with a held-out list that evaluation leaves out."""
    benchmark = _Benchmark()
    monkeypatch.setattr(
        eval_runner.LIBEROBenchmark, "from_config", lambda cfg: benchmark
    )
    (tmp_path / "run_identity.json").write_text(
        json.dumps({"files": {"data.held_out": "abc"}})
    )
    cfg = RunConfig(
        name="run",
        device="cpu",
        backend=BackendConfig(name="mock"),
        data=DataConfig(),
        eval=EvalConfig(output_dir=str(tmp_path / "eval")),
    )

    with pytest.raises(ValueError, match=r"list \(none\) differs"):
        eval_runner.run_eval(
            cfg, _Backend(), None, tmp_path, now_iso(), time.time(), {}
        )
    assert benchmark.evaluated == []
