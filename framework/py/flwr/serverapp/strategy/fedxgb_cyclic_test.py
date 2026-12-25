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

from . import strategy_utils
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
        train_msgs = list(
            strategy.configure_train(server_round, arrays, ConfigRecord(), grid)
        )
        evaluate_msgs = list(
            strategy.configure_evaluate(server_round, arrays, ConfigRecord(), grid)
        )

        # Assert: exactly one message per enabled stage in each round
        assert [msg.metadata.message_type for msg in train_msgs] == (
            [MessageType.TRAIN] if fraction_train else []
        )
        assert [msg.metadata.message_type for msg in evaluate_msgs] == (
            [MessageType.EVALUATE] if fraction_evaluate else []
        )
        train_nodes.extend(msg.metadata.dst_node_id for msg in train_msgs)
        evaluate_nodes.extend(msg.metadata.dst_node_id for msg in evaluate_msgs)

    # Assert: all nodes are visited once
    assert sorted(train_nodes) == (NODE_IDS if fraction_train else [])
    assert sorted(evaluate_nodes) == (NODE_IDS if fraction_evaluate else [])


def test_configure_evaluate_waits_for_nodes_without_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test that evaluation uses its own minimum number of nodes."""
    # Prepare: no node is connected at first, two nodes connect later
    monkeypatch.setattr(strategy_utils, "sleep", Mock())
    strategy = FedXgbCyclic(fraction_train=0.0, fraction_evaluate=1.0)
    grid = Mock(get_node_ids=Mock(side_effect=[[], NODE_IDS[:2]]))
    arrays = ArrayRecord([np.array([1, 2, 3], dtype=np.uint8)])

    # Execute
    messages = list(strategy.configure_evaluate(1, arrays, ConfigRecord(), grid))

    # Assert
    assert len(messages) == 1
    assert messages[0].metadata.dst_node_id in NODE_IDS[:2]
