"""A held-out task list must name the dataset task that each of its indices removes."""

from __future__ import annotations

import pytest

from decent_vla.dataset import EpisodeMeta, HeldOutSpec, HeldOutTask, partition_episodes

EPISODES = [
    EpisodeMeta(episode_index=i, task_index=i % 4, task_name=f"task {i % 4}")
    for i in range(16)
]


def _held_out(dataset_task_index, task_name):
    task = HeldOutTask(
        suite="libero_goal",
        dataset_task_index=dataset_task_index,
        eval_task_id=0,
        task_name=task_name,
    )
    return HeldOutSpec(tasks=(task,))


def test_held_out_task_is_removed_from_every_client():
    """Check that no client receives the episodes of a held-out task."""
    chunks, manifest = partition_episodes(
        EPISODES, "task_round_robin", 2, held_out=_held_out(3, "Task_3")
    )

    assert sorted(i for chunk in chunks for i in chunk) == [
        e.episode_index for e in EPISODES if e.task_index != 3
    ]
    assert manifest.held_out_task_indices == [3]


def test_held_out_index_of_another_task_is_rejected():
    """Check that a held-out index naming another task raises."""
    with pytest.raises(
        ValueError, match=r"dataset_task_index 2, which is \['task 2'\]"
    ):
        partition_episodes(
            EPISODES, "task_round_robin", 2, held_out=_held_out(2, "task 3")
        )


def test_assignment_hash_is_the_same_on_sites_with_their_own_dataset_folders():
    """Check that the assignment hash ignores the site's dataset folder."""

    def manifest(location):
        return partition_episodes(
            EPISODES, "task_round_robin", 2, dataset_repo_id=location
        )[1]

    site_a, site_b = manifest("/site-a/data/goal"), manifest("/site-b/data/goal")

    assert site_a.content_hash() != site_b.content_hash()
    assert site_a.assignment_hash() == site_b.assignment_hash()
