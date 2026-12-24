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
"""FedXgbCyclic tests."""


from unittest.mock import Mock

import numpy as np
import pytest

from flwr.app import ArrayRecord, ConfigRecord, MessageType
from flwr.supercore.task_identity import TaskIdentity

from .fedxgb_cyclic import FedXgbCyclic

NODE_IDS = [11, 22, 33]


@pytest.fixture(autouse=True)
def _task_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the task identity required to create messages."""
    monkeypatch.setattr(TaskIdentity, "_task_id", 123)
    monkeypatch.setattr(TaskIdentity, "_run_id", 456)
    monkeypatch.setattr(TaskIdentity, "_node_id", 789)


@pytest.mark.parametrize(
    ("fraction_train", "fraction_evaluate"),
    [(1.0, 1.0), (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)],
)
def test_configure_respects_fractions(
    fraction_train: float, fraction_evaluate: float
) -> None:
    """Test that a stage is skipped if and only if its fraction is 0."""
    # Prepare
    strategy = FedXgbCyclic(
        fraction_train=fraction_train, fraction_evaluate=fraction_evaluate
    )
    grid = Mock(get_node_ids=Mock(return_value=NODE_IDS))
    arrays = ArrayRecord([np.array([1, 2, 3], dtype=np.uint8)])
    train_nodes: list[int] = []
    evaluate_nodes: list[int] = []

    # Execute
    for server_round in range(1, len(NODE_IDS) + 1):
        for msg in strategy.configure_train(server_round, arrays, ConfigRecord(), grid):
            assert msg.metadata.message_type == MessageType.TRAIN
            train_nodes.append(msg.metadata.dst_node_id)
        for msg in strategy.configure_evaluate(
            server_round, arrays, ConfigRecord(), grid
        ):
            assert msg.metadata.message_type == MessageType.EVALUATE
            evaluate_nodes.append(msg.metadata.dst_node_id)

    # Assert: one node per round, and all nodes are visited once
    assert sorted(train_nodes) == (NODE_IDS if fraction_train else [])
    assert sorted(evaluate_nodes) == (NODE_IDS if fraction_evaluate else [])
