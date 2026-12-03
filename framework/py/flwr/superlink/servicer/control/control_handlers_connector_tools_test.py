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
"""Tests for Control API connector tool discovery."""

from dataclasses import replace
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

import pytest

from flwr.common.constant import INT64_MAX_VALUE
from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    ConnectorTool,
    ListConnectorToolsRequest,
    ListConnectorToolsResponse,
)
from flwr.server.superlink.linkstate import LinkState
from flwr.supercore.auth.typing import AuthenticatedUser
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.task_process.connector import registry as connector_registry
from flwr.supercore.task_process.connector.definition import (
    ActionAccess,
    ActionDefinition,
)
from flwr.supercore.typing import ConnectorRecord

from . import control_handlers

_ACCOUNT = AuthenticatedUser(user_id="owner", handle="owner")


def _state(connector: ConnectorRecord | None) -> Mock:
    state = Mock(spec=LinkState)
    state.get_connector_by_id.return_value = connector
    state.federation_manager = Mock()
    state.federation_manager.exists.return_value = True
    state.federation_manager.has_member.return_value = True
    return state


def _connector(
    federation_id: str | None = "@owner/federation", agent_id: UUID | None = None
) -> ConnectorRecord:
    return ConnectorRecord(
        connector_id=7,
        federation_id=federation_id,
        connector_ref="slack",
        credentials_json='{"access_token":"secret"}',
        config_json='{"team":"example"}',
        agent_id=agent_id,
    )


def test_list_connector_tools_returns_all_discovered_actions_enabled() -> None:
    """Return normalized metadata without passing credentials to the response."""
    state = _state(_connector())
    actions = [
        ActionDefinition("search_threads", "Search", ActionAccess.READ, {}),
        ActionDefinition("send_message", "Send", ActionAccess.WRITE, {}),
    ]
    with (
        patch.object(
            control_handlers,
            "load_connector_credentials",
            return_value={"access_token": "secret"},
        ) as credentials,
        patch.object(
            connector_registry,
            "discover_connector_actions",
            return_value=actions,
        ) as discover,
    ):
        response = control_handlers.list_connector_tools(
            ListConnectorToolsRequest(connector_id=7), _ACCOUNT, state
        )

    assert response == ListConnectorToolsResponse(
        tools=[
            ConnectorTool(
                name="search_threads",
                description="Search",
                action_type="read",
                permission="always",
            ),
            ConnectorTool(
                name="send_message",
                description="Send",
                action_type="write",
                permission="always",
            ),
        ]
    )
    assert b"secret" not in response.SerializeToString()
    credentials.assert_called_once_with(state.get_connector_by_id.return_value, state)
    discover.assert_called_once_with(
        "slack", {"access_token": "secret"}, {"team": "example"}
    )


def test_list_connector_tools_distinguishes_empty_catalog_from_failure() -> None:
    """An empty MCP result succeeds, while a failed request stays an error."""
    state = _state(_connector())
    with (
        patch.object(control_handlers, "load_connector_credentials", return_value={}),
        patch.object(connector_registry, "discover_connector_actions") as discover,
    ):
        discover.return_value = []
        assert (
            control_handlers.list_connector_tools(
                ListConnectorToolsRequest(connector_id=7), _ACCOUNT, state
            )
            == ListConnectorToolsResponse()
        )
        discover.side_effect = RuntimeError("secret token")
        with pytest.raises(FlowerError) as error:
            control_handlers.list_connector_tools(
                ListConnectorToolsRequest(connector_id=7), _ACCOUNT, state
            )

    assert error.value.code == ApiErrorCode.CONNECTOR_FAILURE
    assert "secret" not in str(error.value)


def test_list_connector_tools_refreshes_credentials_server_side() -> None:
    """Persist a refreshed token and send only its access token to discovery."""
    state = _state(
        replace(
            _connector(),
            credentials_json=(
                '{"access_token":"old","refresh_token":"refresh-secret",'
                '"expires_at":0}'
            ),
        )
    )
    flow = Mock()
    flow.refresh_credentials.return_value = {
        "access_token": "new",
        "refresh_token": "rotated-secret",
    }
    state.update_connector_credentials.side_effect = (
        lambda _id, _current, update: update()
    )
    with (
        patch.dict(connector_registry.OAUTH_FLOWS, {"slack": flow}, clear=True),
        patch.object(
            connector_registry,
            "discover_connector_actions",
            return_value=[],
        ) as discover,
    ):
        control_handlers.list_connector_tools(
            ListConnectorToolsRequest(connector_id=7), _ACCOUNT, state
        )

    state.update_connector_credentials.assert_called_once()
    discover.assert_called_once_with(
        "slack", {"access_token": "new"}, {"team": "example"}
    )


def test_list_connector_tools_hides_refresh_failure() -> None:
    """Do not include OAuth secrets in a refresh error or call MCP afterward."""
    state = _state(
        replace(
            _connector(),
            credentials_json=(
                '{"access_token":"old","refresh_token":"refresh-secret",'
                '"expires_at":0}'
            ),
        )
    )
    state.update_connector_credentials.side_effect = RuntimeError("refresh-secret")
    with patch.object(connector_registry, "discover_connector_actions") as discover:
        with pytest.raises(FlowerError) as error:
            control_handlers.list_connector_tools(
                ListConnectorToolsRequest(connector_id=7), _ACCOUNT, state
            )
    assert error.value.code == ApiErrorCode.CONNECTOR_FAILURE
    assert "refresh-secret" not in str(error.value)
    discover.assert_not_called()


@pytest.mark.parametrize("connector_id", [0, INT64_MAX_VALUE + 1])
def test_list_connector_tools_rejects_invalid_id(connector_id: int) -> None:
    """Reject invalid IDs before reading any connection or credentials."""
    state = _state(None)
    with pytest.raises(FlowerError) as error:
        control_handlers.list_connector_tools(
            ListConnectorToolsRequest(connector_id=connector_id), _ACCOUNT, state
        )
    assert error.value.code == ApiErrorCode.INVALID_CONNECTOR_REQUEST
    state.get_connector_by_id.assert_not_called()


def test_list_connector_tools_hides_unowned_federation_connection() -> None:
    """Do not discover tools or reveal the existence of another owner's connection."""
    state = _state(_connector())
    state.federation_manager.has_member.return_value = False
    with patch.object(control_handlers, "load_connector_credentials") as credentials:
        with pytest.raises(FlowerError) as error:
            control_handlers.list_connector_tools(
                ListConnectorToolsRequest(connector_id=7), _ACCOUNT, state
            )
    assert error.value.code == ApiErrorCode.CONNECTOR_NOT_FOUND
    credentials.assert_not_called()


def test_list_connector_tools_hides_missing_connection() -> None:
    """Use the same error for absent and inaccessible connections."""
    state = _state(None)
    with pytest.raises(FlowerError) as error:
        control_handlers.list_connector_tools(
            ListConnectorToolsRequest(connector_id=7), _ACCOUNT, state
        )
    assert error.value.code == ApiErrorCode.CONNECTOR_NOT_FOUND


def test_list_connector_tools_checks_agent_owner() -> None:
    """Allow only the account that owns an agent-scoped connection."""
    agent_id = uuid4()
    state = _state(_connector(federation_id=None, agent_id=agent_id))
    state.get_agent.return_value = None
    with pytest.raises(FlowerError) as error:
        control_handlers.list_connector_tools(
            ListConnectorToolsRequest(connector_id=7), _ACCOUNT, state
        )
    assert error.value.code == ApiErrorCode.CONNECTOR_NOT_FOUND
    state.get_agent.assert_called_once_with(_ACCOUNT.user_id, agent_id)
    state.federation_manager.has_member.assert_not_called()

    state.get_agent.return_value = Mock()
    with (
        patch.object(control_handlers, "load_connector_credentials", return_value={}),
        patch.object(
            connector_registry,
            "discover_connector_actions",
            return_value=[],
        ),
    ):
        assert (
            control_handlers.list_connector_tools(
                ListConnectorToolsRequest(connector_id=7), _ACCOUNT, state
            )
            == ListConnectorToolsResponse()
        )
