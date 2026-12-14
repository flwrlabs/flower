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
"""Tests for the Runtime connector task exchange."""

from unittest.mock import Mock, patch

import pytest

from flwr.common.serde import message_from_proto, message_to_proto
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    CreateTaskRequest,
    CreateTaskResponse,
    PullTaskMessageRequest,
    PullTaskMessageResponse,
)
from flwr.supercore.constant import TaskType
from flwr.supercore.json_message.connector_message import (
    ConnectorRequest,
    ConnectorResponse,
)
from flwr.supercore.task_identity import TaskIdentity

from .connector_client import ConnectorClient


@pytest.mark.parametrize("matching_reply", [True, False])
def test_connector_reply(matching_reply: bool) -> None:
    """Pull only from the new task and accept only a reply to this request."""
    stub = Mock()
    stub.CreateTask.return_value = CreateTaskResponse(task_id=456)

    def respond(request: PullTaskMessageRequest) -> PullTaskMessageResponse:
        assert request == PullTaskMessageRequest(limit=1, src_task_id=456)
        sent = stub.PushTaskMessage.call_args.args[0].message
        message = ConnectorRequest.from_message(message_from_proto(sent))
        assert message.metadata.dst_task_id == 456
        assert message.payload == {
            "name": "example_Search",
            "call_id": "call-1",
            "arguments": {"limit": 3},
        }
        assert message.metadata.message_id
        with patch.object(TaskIdentity, "_task_id", 456):
            reply = ConnectorResponse(
                dst_task_id=789,
                name="example_Search",
                call_id="call-1",
                output="done",
                error=None,
                reply_to_message_id=(
                    message.metadata.message_id if matching_reply else "other"
                ),
            )
        return PullTaskMessageResponse(messages=[message_to_proto(reply)])

    stub.PullTaskMessage.side_effect = respond
    client = ConnectorClient(stub)

    def call() -> object:
        return client.call_connector(
            connector_ref="example",
            name="example_Search",
            call_id="call-1",
            arguments={"limit": 3},
            connector_id=42,
        )

    with patch.multiple(TaskIdentity, _task_id=789, _run_id=123, _node_id=1):
        if matching_reply:
            assert call() == "done"
        else:
            with pytest.raises(RuntimeError, match="does not reply"):
                call()
    stub.CreateTask.assert_called_once_with(
        CreateTaskRequest(
            type=TaskType.CONNECTOR, connector_ref="example", connector_id=42
        )
    )
