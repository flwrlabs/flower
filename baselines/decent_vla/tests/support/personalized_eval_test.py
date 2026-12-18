"""Personalized evaluation maps each client's tasks onto the evaluated suites."""

from __future__ import annotations

import pytest

from decent_vla.support.personalized_eval import _client_task_filter

NAME_MAPS = {
    "libero_goal": {0: "open the drawer", 1: "push the plate"},
    "libero_spatial": {0: "pick up the bowl"},
}


def test_tasks_of_suites_left_out_of_the_evaluation_are_skipped():
    """Check that tasks of suites not evaluated are skipped."""
    names = ["Open the drawer", "pick_up_the_bowl"]

    assert _client_task_filter(names, NAME_MAPS, {"libero_goal"}) == {
        "libero_goal": [0]
    }
    assert _client_task_filter(names, NAME_MAPS) == {
        "libero_goal": [0],
        "libero_spatial": [0],
    }


def test_a_task_of_no_suite_is_still_an_error():
    """Check that a task found in no suite raises."""
    with pytest.raises(ValueError, match="not found in any eval suite"):
        _client_task_filter(["fly away"], NAME_MAPS, {"libero_goal"})
