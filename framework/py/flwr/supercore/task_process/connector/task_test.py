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
"""Connector task credential-resolution tests."""

import traceback
import unittest
from unittest.mock import ANY, Mock, patch

import pytest

from flwr.common.serde import message_from_proto, message_to_proto
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    GetConnectorRequest,
    GetConnectorResponse,
    PullTaskMessageResponse,
)
from flwr.supercore.json_message.connector_message import (
    ConnectorRequest,
    ConnectorResponse,
)
from flwr.supercore.task_identity import TaskIdentity

from . import registry
from .definition import ConnectorDefinition, ConnectorExecutionContext
from .http import ConnectorApiError
from .task import _pull_connector_request, handle_task


class NotionTestApiError(ConnectorApiError):
    """Secret-safe test error matching the Notion provider."""

    provider = "Notion"


def _connector_request(name: str) -> ConnectorRequest:
    """Build a connector request with routed task metadata."""
    request = ConnectorRequest(
        dst_task_id=22,
        name=name,
        call_id="call-1",
        arguments={"query": "release notes"},
    )
    request.metadata.__dict__["_run_id"] = 7
    request.metadata.__dict__["_message_id"] = "request-message-id"
    request.metadata.src_task_id = 11
    return request


def _pushed_response(stub: Mock) -> ConnectorResponse:
    """Parse the connector response pushed through a mocked stub."""
    pushed = stub.PushTaskMessage.call_args.args[0].message
    return ConnectorResponse.from_message(message_from_proto(pushed))


def test_initial_request_times_out() -> None:
    """Stop polling when the caller never sends the request."""
    stub = Mock()
    stub.PullTaskMessage.return_value = PullTaskMessageResponse()

    with (
        patch("time.monotonic", side_effect=[0, 0, 60]),
        patch("time.sleep"),
        pytest.raises(TimeoutError, match="initial connector request"),
    ):
        _pull_connector_request(stub)

    stub.PullTaskMessage.assert_called_once()


def test_initial_request_after_empty_poll() -> None:
    """An empty poll can be followed by a valid request before the deadline."""
    stub = Mock()
    with patch.multiple(TaskIdentity, _task_id=11, _run_id=7, _node_id=1):
        request = _connector_request("notion_search")
    stub.PullTaskMessage.side_effect = [
        PullTaskMessageResponse(),
        PullTaskMessageResponse(messages=[message_to_proto(request)]),
    ]

    with patch("time.sleep"):
        received = _pull_connector_request(stub)

    assert received.payload == request.payload


class TestHandleTask(unittest.TestCase):
    """Test credential-backed connector task execution."""

    def setUp(self) -> None:
        """Set up the common connector task mocks and registry patches."""
        identity_patcher = patch.multiple(
            TaskIdentity, _task_id=22, _run_id=7, _node_id=1
        )
        identity_patcher.start()
        self.addCleanup(identity_patcher.stop)
        self.stub = Mock()
        self.stub.GetConnector.return_value = GetConnectorResponse(
            connector_ref="notion",
            credentials_json='{"token":"secret"}',
            config_json="{}",
        )
        self.provider = Mock()
        self.pull_connector_request = self.enterContext(
            patch("flwr.supercore.task_process.connector.task._pull_connector_request")
        )
        self.connectors_by_tool = (
            registry._CONNECTORS_BY_TOOL  # pylint: disable=protected-access
        )
        self.enterContext(patch.dict(self.connectors_by_tool, clear=True))

    def test_site_task_rejects_substituted_tool(self) -> None:
        """Never run a tool selected by the caller under a dataset task token."""
        self._configure_connector("unrelated")
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            handle_task(self.stub, expected_ref="dataset")
        self.provider.assert_not_called()
        self.stub.GetConnector.assert_not_called()

    def _configure_connector(self, name: str, connector_ref: str | None = None) -> None:
        """Configure the request and registry entry for one connector tool."""
        self.pull_connector_request.return_value = _connector_request(name)
        self.connectors_by_tool[name] = ConnectorDefinition(
            ref=connector_ref or name,
            tools=(),
            executors={name: self.provider},
            credential_request=lambda _: GetConnectorRequest(),
        )

    def test_passes_credentials_to_matching_provider(self) -> None:
        """Credential-backed providers should receive credentials and config."""
        tool_name = "notion_search"
        self._configure_connector(tool_name, connector_ref="notion")
        self.stub.GetConnector.return_value = GetConnectorResponse(
            connector_ref="notion",
            credentials_json='{"token":"secret"}',
            config_json='{"workspace":"primary"}',
        )
        self.provider.return_value = {"pages": 3}

        handle_task(client=self.stub)

        self.stub.GetConnector.assert_called_once_with(GetConnectorRequest())
        arguments, context = self.provider.call_args.args
        assert arguments == {"query": "release notes"}
        assert context == ConnectorExecutionContext(
            credentials={"token": "secret"},
            config={"workspace": "primary"},
            usage_recorder=ANY,
        )
        assert _pushed_response(self.stub).payload == {
            "name": tool_name,
            "call_id": "call-1",
            "output": {"pages": 3},
            "error": None,
        }

    def test_rejects_credentials_for_different_connector(self) -> None:
        """Providers should receive only their connector's secrets."""
        self._configure_connector("github")

        with self.assertRaisesRegex(
            RuntimeError, "Credential-backed connector execution failed."
        ):
            handle_task(client=self.stub)

        self.provider.assert_not_called()

    def test_does_not_expose_credentials_in_provider_errors(self) -> None:
        """Credential-backed provider failures should not expose secret values."""
        secret = "TOP-SECRET-TOKEN"
        self._configure_connector("notion")
        self.stub.GetConnector.return_value = GetConnectorResponse(
            connector_ref="notion",
            credentials_json=f'{{"token":"{secret}"}}',
            config_json="{}",
        )
        self.provider.side_effect = RuntimeError(f"Provider rejected {secret}")

        with self.assertRaises(RuntimeError) as error:
            handle_task(client=self.stub)

        response = _pushed_response(self.stub)
        self.provider.assert_called_once()
        assert str(error.exception) == "Credential-backed connector execution failed."
        assert response.payload["error"] == {
            "code": "connector_error",
            "message": "Connector execution failed.",
        }
        assert secret not in str(error.exception)
        assert secret not in str(response.payload)
        assert secret not in "".join(traceback.format_exception(error.exception))
        assert error.exception.__context__ is None

    def test_exposes_provider_error_details(self) -> None:
        """Credential-backed providers should return readable error details."""
        self._configure_connector("notion", connector_ref="notion")
        self.provider.side_effect = NotionTestApiError(
            "validation_error", 400, "Participants must be email addresses"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            r"Notion API request failed: validation_error \(400\): "
            r"Participants must be email addresses\.",
        ):
            handle_task(client=self.stub)

        assert _pushed_response(self.stub).payload["error"] == {
            "code": "connector_error",
            "message": (
                "Notion API request failed: validation_error (400): "
                "Participants must be email addresses."
            ),
        }
