"""Evaluation seeds the policy's action noise per episode."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from flowertune_vla.libero import check_held_out, seed_episode
from flowertune_vla.support.partitioning import HeldOutTask


def _draw(*episode):
    seed_episode(*episode)
    return torch.rand(4), np.random.rand(4)


def test_an_episode_draws_the_same_noise_whatever_ran_before():
    first = _draw(7, "libero_goal", 3, 1)
    _draw(7, "libero_spatial", 0, 0)  # another suite evaluated in between
    again = _draw(7, "libero_goal", 3, 1)

    torch.testing.assert_close(again[0], first[0], rtol=0, atol=0)
    np.testing.assert_array_equal(again[1], first[1])


def test_seed_suite_task_and_episode_each_change_the_noise():
    base = _draw(7, "libero_goal", 3, 1)[0]
    for other in (
        (8, "libero_goal", 3, 1),
        (7, "libero_object", 3, 1),
        (7, "libero_goal", 4, 1),
        (7, "libero_goal", 3, 2),
    ):
        assert not torch.equal(_draw(*other)[0], base)


def _held_out(suite="libero_goal", eval_task_id=3):
    return HeldOutTask(
        suite=suite, dataset_task_index=13, eval_task_id=eval_task_id, task_name="t"
    )


def test_held_out_task_of_the_benchmark_is_accepted():
    check_held_out([_held_out(), _held_out("libero_10", 9)])


@pytest.mark.parametrize(
    ("task", "message"),
    [
        (_held_out(suite="libero_gaol"), "names suite 'libero_gaol'"),
        (_held_out(suite="goal"), "names suite 'goal'"),
        (_held_out(eval_task_id=10), "has eval_task_id 10"),
        (_held_out(eval_task_id=-1), "has eval_task_id -1"),
    ],
)
def test_held_out_task_outside_the_benchmark_is_rejected(task, message):
    """It would tag nothing, and the task it meant would be reported as seen."""
    with pytest.raises(ValueError, match=message):
        check_held_out([task])


def test_held_out_id_of_another_task_is_rejected():
    names = {"libero_goal": {3: "Open the  drawer", 4: "push the plate"}}

    check_held_out([_held_out()], lambda suite: {3: "t"})
    task = HeldOutTask(
        suite="libero_goal",
        dataset_task_index=13,
        eval_task_id=4,
        task_name="open_the_drawer",
    )
    with pytest.raises(ValueError, match="which is 'push the plate' in libero_goal"):
        check_held_out([task], names.__getitem__)
    check_held_out([dataclasses.replace(task, eval_task_id=3)], names.__getitem__)


def test_rollouts_without_steps_are_rejected():
    from flowertune_vla.config import BenchmarkConfig
    from flowertune_vla.libero import LIBEROBenchmark

    with pytest.raises(ValueError, match="max_steps=0"):
        LIBEROBenchmark(BenchmarkConfig(extra={"max_steps": 0}))
