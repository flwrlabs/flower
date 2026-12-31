# Copyright 2026 Flower Labs GmbH. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for XGBoost bagging across the two strategy APIs."""

import json
from collections.abc import Callable

import pytest

from flwr.server.strategy.fedxgb_bagging import aggregate
from flwr.serverapp.strategy.strategy_utils import aggregate_bagging


def _booster(groups: list[int], boundaries: list[int]) -> bytes:
    """Build the fields the merge reads from an XGBoost JSON model."""
    model = {
        "gbtree_model_param": {
            "num_trees": str(len(groups)),
            "num_parallel_tree": str(groups[: boundaries[1]].count(0)),
        },
        "trees": [{"id": index} for index in range(len(groups))],
        "tree_info": groups,
        "iteration_indptr": boundaries,
    }
    return json.dumps({"learner": {"gradient_booster": {"model": model}}}).encode()


@pytest.mark.parametrize("merge", [aggregate, aggregate_bagging])
@pytest.mark.parametrize("groups", [[0], [0, 0], [0, 1, 2], [0, 0, 1, 1, 2, 2]])
def test_bagging_preserves_class_groups_and_rounds(
    merge: Callable[[bytes, bytes], bytes], groups: list[int]
) -> None:
    """Append both local rounds and every output group from the client."""
    width = len(groups)
    original = _booster(groups, [0, width])
    update = _booster(groups * 2, [0, width, width * 2])

    result = json.loads(merge(original, update))["learner"]["gradient_booster"]["model"]

    assert result["gbtree_model_param"]["num_trees"] == str(width * 3)
    assert result["trees"] == [{"id": index} for index in range(width * 3)]
    assert result["tree_info"] == groups * 3
    assert result["iteration_indptr"] == [0, width, width * 2, width * 3]


@pytest.mark.parametrize("merge", [aggregate, aggregate_bagging])
def test_bagging_handles_empty_model_or_update(
    merge: Callable[[bytes, bytes], bytes],
) -> None:
    """Use the first model unchanged and skip empty replies."""
    model = _booster([0, 1, 2], [0, 3])

    assert merge(b"", model) == model
    assert merge(model, b"") == model
    assert merge(b"", b"") == b""
