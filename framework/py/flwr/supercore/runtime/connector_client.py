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
"""One request and reply with a process-isolated connector task."""

from __future__ import annotations

import time

from flwr.app import Message
from flwr.common.serde import message_from_proto, message_to_proto
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    CreateTaskRequest,
    PullTaskMessageRequest,
    PushTaskMessageRequest,
)
from flwr.supercore.constant import TaskType
from flwr.supercore.json_message.connector_message import (
    ConnectorRequest,
    ConnectorResponse,
)
from flwr.supercore.runtime.runtime_http_client import RuntimeHttpClient
from flwr.supercore.typing import JSONObject, JSONValue

_DEFAULT_TASK_REPLY_TIMEOUT = 300.0
_DEFAULT_TASK_REPLY_POLL_INTERVAL = 0.25


class ConnectorClient:
    """Exchange task messages through the authenticated Runtime client."""

    def __init__(self, stub: RuntimeHttpClient) -> None:
        self._stub = stub

    def call_connector(  # pylint: disable=too-many-arguments
        self,
        *,
        connector_ref: str,
        name: str,
        call_id: str,
        arguments: JSONObject,
        connector_id: int | None = None,
    ) -> JSONValue:
        """Launch a connector and wait for its correlated response."""
        # The Runtime resolves the connection in the authenticated task's run.
        create_res = self._stub.CreateTask(
            CreateTaskRequest(
                type=TaskType.CONNECTOR,
                connector_ref=connector_ref,
                connector_id=connector_id,
            )
        )
        if not create_res.HasField("task_id"):
            raise RuntimeError("Connector task could not be created.")

        connector_task_id = create_res.task_id
        message = ConnectorRequest(
            dst_task_id=connector_task_id,
            name=name,
            call_id=call_id,
            arguments=arguments,
        )
        response_message = self._send_and_receive(message)
        response = ConnectorResponse.from_message(response_message)
        response_payload = response.payload

        error = response_payload.get("error")
        if error is not None:
            if isinstance(error, dict) and isinstance(error.get("message"), str):
                raise RuntimeError(f"Connector '{name}' failed: {error['message']}")
            raise RuntimeError(f"Connector '{name}' failed.")

        return response_payload["output"]

    def _push_task_message(self, message: Message) -> None:
        """Assign the request ID used to match the reply before sending."""
        message.metadata.__dict__["_message_id"] = message.object_id
        self._stub.PushTaskMessage(
            PushTaskMessageRequest(message=message_to_proto(message))
        )

    def _pull_task_messages(self, src_task_id: int) -> list[Message]:
        """Pull pending task messages from one child task."""
        res = self._stub.PullTaskMessage(
            PullTaskMessageRequest(limit=1, src_task_id=src_task_id)
        )
        return [message_from_proto(msg) for msg in res.messages]

    def _send_and_receive(self, message: Message) -> Message:
        """Send one message and wait for its destination child task's direct reply.

        Callers expect a strict one-request-one-reply exchange with
        child tasks, so any non-matching pulled message is treated as an error.
        """
        child_task_id = message.metadata.dst_task_id
        if child_task_id is None:
            raise ValueError("Task message requires a destination task ID.")

        # Push the message to the child task
        self._push_task_message(message)
        message_id = message.metadata.message_id

        # Pull until a message arrives that replies to the pushed message, or timeout
        deadline = time.monotonic() + _DEFAULT_TASK_REPLY_TIMEOUT
        while True:
            # The request destination becomes the source of its reply.
            for pulled_msg in self._pull_task_messages(src_task_id=child_task_id):
                if pulled_msg.metadata.reply_to_message_id != message_id:
                    raise RuntimeError(
                        "Received a message that does not reply to the request."
                    )
                return pulled_msg

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for child task response.")

            time.sleep(min(_DEFAULT_TASK_REPLY_POLL_INTERVAL, remaining))
