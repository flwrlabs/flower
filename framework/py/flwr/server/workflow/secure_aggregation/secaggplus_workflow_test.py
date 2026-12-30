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
"""Tests for the SecAgg+ workflow."""


from typing import cast
from unittest.mock import Mock

import pytest

from flwr.app import ArrayRecord, ConfigRecord, Message, RecordDict
from flwr.client.mod.secure_aggregation.secaggplus_mod import (
    SecAggPlusState,
    _setup,
    _share_keys,
)
from flwr.common import FitIns, Parameters
from flwr.common.secure_aggregation.secaggplus_constants import RECORD_KEY_CONFIGS, Key
from flwr.server.workflow.constant import MAIN_CONFIGS_RECORD, MAIN_PARAMS_RECORD
from flwr.server.workflow.constant import Key as WorkflowKey
from flwr.supercore.task_identity import TaskIdentity

from .secaggplus_workflow import SecAggPlusWorkflow, WorkflowState


@pytest.fixture(autouse=True)
def task_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the task identity required to create messages."""
    monkeypatch.setattr(TaskIdentity, "_task_id", 123)
    monkeypatch.setattr(TaskIdentity, "_run_id", 456)
    monkeypatch.setattr(TaskIdentity, "_node_id", 789)


def _run_setup_stage(
    num_nodes: int,
    num_shares: int | float,
    reconstruction_threshold: int | float = 2,
) -> tuple[WorkflowState, list[Message]]:
    """Run the setup stage and return the workflow state and the sent messages."""
    proxies = [Mock(node_id=node_id) for node_id in range(1, num_nodes + 1)]
    context = Mock(
        state=RecordDict(
            {
                MAIN_CONFIGS_RECORD: ConfigRecord({WorkflowKey.CURRENT_ROUND: 1}),
                MAIN_PARAMS_RECORD: ArrayRecord(),
            }
        )
    )
    context.strategy.configure_fit.return_value = [
        (proxy, FitIns(Parameters(tensors=[], tensor_type=""), {})) for proxy in proxies
    ]
    sent_msgs: list[Message] = []

    def send_and_receive(
        messages: list[Message], timeout: float | None = None
    ) -> list[Message]:
        _ = timeout
        sent_msgs.extend(messages)
        return []

    grid = Mock()
    grid.send_and_receive.side_effect = send_and_receive

    workflow = SecAggPlusWorkflow(
        num_shares=num_shares, reconstruction_threshold=reconstruction_threshold
    )
    state = WorkflowState()
    workflow.setup_stage(grid, context, state)
    return state, sent_msgs


@pytest.mark.parametrize(
    "num_nodes, num_shares",
    [
        (10, 3),
        (10, 4),  # Even `num_shares` is incremented by the workflow
        (10, 6),
        (5, 6),  # `num_shares` larger than the number of sampled nodes
        (10, 0.4),
        (4, 4),  # Even `num_shares` equal to the number of sampled nodes
    ],
)
def test_setup_stage_share_number_covers_all_neighbours(
    num_nodes: int, num_shares: int | float
) -> None:
    """Test that clients are told to create a share for every neighbour."""
    state, sent_msgs = _run_setup_stage(num_nodes, num_shares)

    # Assert
    assert len(sent_msgs) == num_nodes
    for msg in sent_msgs:
        configs = msg.content.config_records[RECORD_KEY_CONFIGS]
        assert configs[Key.SHARE_NUMBER] == state.num_shares
        neighbours = state.nid_to_neighbours[msg.metadata.dst_node_id]
        assert len(neighbours) <= state.num_shares


@pytest.mark.parametrize(
    "num_nodes, num_shares, reconstruction_threshold, expected_threshold",
    [
        (10, 4, 0.6, 3),  # Threshold is derived from the incremented `num_shares`
        (9, 10, 0.9, 9),  # `num_shares` above the number of nodes is not incremented
    ],
)
def test_setup_stage_threshold_uses_adjusted_share_number(
    num_nodes: int,
    num_shares: int,
    reconstruction_threshold: float,
    expected_threshold: int,
) -> None:
    """Test that a float threshold is computed from the adjusted share number."""
    state, sent_msgs = _run_setup_stage(num_nodes, num_shares, reconstruction_threshold)

    # Assert
    assert state.threshold == expected_threshold
    for msg in sent_msgs:
        configs = msg.content.config_records[RECORD_KEY_CONFIGS]
        assert configs[Key.THRESHOLD] == expected_threshold
        neighbours = state.nid_to_neighbours[msg.metadata.dst_node_id]
        assert len(neighbours) >= expected_threshold


def test_even_num_shares_allows_clients_to_share_keys() -> None:
    """Test that clients can share keys when `num_shares` is an even integer."""
    state, sent_msgs = _run_setup_stage(num_nodes=10, num_shares=4)

    # Execute the client-side setup with the configs sent by the workflow
    client_states: dict[int, SecAggPlusState] = {}
    for msg in sent_msgs:
        configs = msg.content.config_records[RECORD_KEY_CONFIGS].copy()
        configs.pop(Key.STAGE)
        client_state = SecAggPlusState(nid=msg.metadata.dst_node_id)
        _setup(client_state, configs)
        client_states[client_state.nid] = client_state

    # Execute the client-side share keys stage with the public keys of neighbours
    for nid, client_state in client_states.items():
        neighbours = state.nid_to_neighbours[nid]
        public_keys = ConfigRecord(
            {
                str(neighbour): [
                    client_states[neighbour].pk1,
                    client_states[neighbour].pk2,
                ]
                for neighbour in neighbours
            }
        )
        res = _share_keys(client_state, public_keys)
        destinations = cast(list[int], res[Key.DESTINATION_LIST])

        # Assert one encrypted share is sent to each neighbour except itself
        assert sorted(destinations) == sorted(neighbours - {nid})
