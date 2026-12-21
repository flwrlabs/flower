# Copyright 2025 Flower Labs GmbH. All Rights Reserved.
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
"""Control API handler tests with in-memory state."""

# pylint: disable=too-many-lines

import hashlib
import json
import os
import unittest
from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, Mock, call, patch

import pytest
from parameterized import parameterized

from flwr.app import ConfigRecord, Context, RecordDict
from flwr.common.constant import (
    NOOP_ACCOUNT_NAME,
    NOOP_FLWR_AID,
    SUPERLINK_NODE_ID,
    Status,
    SubStatus,
)
from flwr.common.serde import user_config_to_proto
from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    AcceptInvitationRequest,
    AcceptInvitationResponse,
    AddNodeToFederationRequest,
    AddNodeToFederationResponse,
    ArchiveFederationRequest,
    ArchiveFederationResponse,
    BeginConnectorOAuthRequest,
    CompleteConnectorOAuthRequest,
    CreateFederationRequest,
    CreateInvitationRequest,
    CreateInvitationResponse,
    DisconnectConnectorRequest,
    GetRunSeriesRequest,
    ListConnectorsRequest,
    ListConnectorToolsRequest,
    ListFederationsRequest,
    ListFederationsResponse,
    ListNodesRequest,
    ListNodesResponse,
    ListRunSeriesRequest,
    ListRunsRequest,
    RegisterNodeRequest,
    RemoveAccountFromFederationRequest,
    RemoveAccountFromFederationResponse,
    RemoveNodeFromFederationRequest,
    RemoveNodeFromFederationResponse,
    ShowFederationRequest,
    ShowFederationResponse,
    StartRunRequest,
    StopRunRequest,
    StreamLogsRequest,
    StreamLogsResponse,
    StreamRunEventsRequest,
    StreamRunEventsResponse,
    UnregisterNodeRequest,
)
from flwr.proto.federation_config_pb2 import SimulationConfig  # pylint: disable=E0611
from flwr.proto.federation_pb2 import Account, Member  # pylint: disable=E0611
from flwr.proto.runseries_pb2 import RunSeries  # pylint: disable=E0611
from flwr.proto.space_pb2 import SpaceParticipant  # pylint: disable=E0611
from flwr.proto.task_pb2 import TaskEvent  # pylint: disable=E0611
from flwr.server.superlink.linkstate import LinkStateFactory
from flwr.supercore.auth.typing import AuthenticatedUser
from flwr.supercore.constant import (
    DEFAULT_FEDERATION_SIMULATION,
    FLWR_IN_MEMORY_DB_NAME,
    NOOP_FEDERATION_ID,
    ActionType,
    RunTime,
    TaskType,
)
from flwr.supercore.date import now
from flwr.supercore.error import ApiErrorCode, EntitlementError, FlowerError
from flwr.supercore.primitives.asymmetric import generate_key_pairs, public_key_to_bytes
from flwr.supercore.run import Run, RunStatus
from flwr.supercore.task_process.connector import registry as connector_registry
from flwr.supercore.task_process.connector.definition import (
    ActionAccess,
    ActionDefinition,
)
from flwr.supercore.typing import (
    AcceptInvitationContext,
    CreateFederationContext,
    CreateInvitationContext,
    JSONObject,
    RegisterSupernodeContext,
    StartRunContext,
)
from flwr.superlink.extensions import (
    RESULT_DELIVERY_CHANNEL_CHAT,
    RESULT_DELIVERY_CHANNEL_LOGS,
)
from flwr.superlink.federation import NoOpFederationManager

from . import control_handlers
from .control_handlers import (
    _derive_run_series_description,
    _format_verification,
    _validate_federation_and_node_in_request,
    _validate_federation_membership_in_request,
)

CONNECTOR_FEDERATION_ID = "@bob/fed-a"
OTHER_CONNECTOR_FEDERATION_ID = "@bob/fed-b"


class _OAuthFlow:
    """Minimal OAuth flow for Control handler tests."""

    connector_ref = "slack"
    display_name = "Slack"
    description = "Connect Slack."

    def __init__(self, fail_exchange: bool = False) -> None:
        self.fail_exchange = fail_exchange
        self.authorization_state: str | None = None
        self.exchanged_codes: list[str] = []

    def resolve_redirect_uri(self, requested_redirect_uri: str) -> str:
        """Return the test callback URI."""
        return requested_redirect_uri.rstrip("/") + "/oauth/callback"

    def build_authorization_url(
        self,
        *,
        redirect_uri: str,
        state: str,
        pkce_challenge: str | None,
    ) -> str:
        """Capture state and return a deterministic authorization URL."""
        _ = redirect_uri, pkce_challenge
        self.authorization_state = state
        return f"https://oauth.example/authorize?state={state}"

    def exchange_code(
        self,
        *,
        code: str,
        redirect_uri: str,
        pkce_verifier: str | None,
    ) -> tuple[JSONObject, JSONObject]:
        """Return test credentials or simulate an exchange failure."""
        _ = redirect_uri, pkce_verifier
        self.exchanged_codes.append(code)
        if self.fail_exchange:
            raise RuntimeError(f"Provider rejected sensitive code {code}")
        return {"access_token": "access-secret"}, {"workspace": "flower"}


shared_account_info: ContextVar[AuthenticatedUser] = ContextVar("test_account_info")


def get_current_account_info() -> AuthenticatedUser:
    """Return the account used by this handler integration test."""
    return shared_account_info.get()


class TestControlHandlersState(unittest.TestCase):  # pylint: disable=R0904
    """Test the shared Control API handlers with real state."""

    def test_derive_run_series_description(self) -> None:
        """Test normalizing, clipping, and omitting the user prompt."""
        self.assertEqual(
            _derive_run_series_description("  Hello\n  from\tthe agent  "),
            "Hello from the agent",
        )
        self.assertEqual(
            _derive_run_series_description("a" * 81),
            f"{'a' * 79}…",
        )
        self.assertEqual(_derive_run_series_description(" \n\t "), "")

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.store = Mock()
        objectstore_factory = Mock(store=Mock(return_value=self.store))
        noop_federation_manager = NoOpFederationManager()
        federation_manager = Mock(wraps=noop_federation_manager)
        federation_manager.exists.return_value = True
        federation_manager.has_member.return_value = True
        federation_manager.get_simulation_config.return_value = None
        self.state_factory = LinkStateFactory(
            FLWR_IN_MEMORY_DB_NAME, federation_manager, objectstore_factory
        )
        account_info = AuthenticatedUser(
            user_id=NOOP_FLWR_AID, handle=NOOP_ACCOUNT_NAME
        )
        self.account_info = account_info
        self.aid: str = account_info.user_id
        shared_account_info.set(account_info)
        self.state = self.state_factory.state()
        noop_federation_manager.linkstate = self.state
        noop_federation_manager.ensure_default_space()
        for space_id in (CONNECTOR_FEDERATION_ID, "@me/fed", "@Team/myproject"):
            self.state.create_space(
                space_id=space_id, participants=[SpaceParticipant(flwr_aid=self.aid)]
            )

        self.oauth_flow = _OAuthFlow()
        oauth_flows_patcher = patch.object(
            connector_registry, "OAUTH_FLOWS", {"slack": self.oauth_flow}
        )
        oauth_flows_patcher.start()
        self.addCleanup(oauth_flows_patcher.stop)

    def _create_dummy_run(self, flwr_aid: str | None) -> int:
        return self.state.create_run(
            "flwr/demo",
            "v0.0.1",
            "hash123",
            {},
            NOOP_FEDERATION_ID,
            None,
            flwr_aid,
            TaskType.SERVER_APP,
        )

    def _create_dummy_run_series(
        self,
        series_id: int,
        *,
        federation_id: str = NOOP_FEDERATION_ID,
        updated_at: str = "2026-05-30T00:00:00+00:00",
        run_ids: list[int] | None = None,
    ) -> None:
        cast(Any, self.state).run_series_store[series_id] = RunSeries(
            series_id=series_id,
            federation=federation_id,
            description=f"series {series_id}",
            created_at="2026-05-29T00:00:00+00:00",
            updated_at=updated_at,
            run_ids=run_ids or [],
        )

    def _begin_connector_oauth(
        self, federation_id: str = CONNECTOR_FEDERATION_ID
    ) -> tuple[str, str]:
        """Begin OAuth and return the persisted session ID and state."""
        response = control_handlers.begin_connector_oauth(
            BeginConnectorOAuthRequest(
                connector_ref=" Slack ",
                redirect_uri="https://client.example/",
                federation=federation_id,
            ),
            get_current_account_info(),
            self.state,
        )
        session = self.state.get_connector_oauth_session(
            oauth_session_id=response.oauth_session_id,
            flwr_aid=self.aid,
        )
        assert session is not None
        self.assertEqual(response.connector_ref, "slack")
        self.assertEqual(session.federation_id, federation_id)
        self.assertEqual(session.redirect_uri, "https://client.example/oauth/callback")
        self.assertTrue(session.pkce_verifier)
        return session.oauth_session_id, session.state

    def test_connector_oauth_flow(self) -> None:
        """Begin and complete a single-use OAuth flow."""
        oauth_session_id, oauth_state = self._begin_connector_oauth()
        request = CompleteConnectorOAuthRequest(
            oauth_session_id=oauth_session_id,
            code=" authorization-code ",
            state=oauth_state,
        )

        with patch.object(
            connector_registry, "discover_connector_actions", return_value=[]
        ):
            response = control_handlers.complete_connector_oauth(
                request, get_current_account_info(), self.state
            )

        connector = self.state.get_connectors_by_ref(CONNECTOR_FEDERATION_ID, "slack")[
            0
        ]
        self.assertEqual(response.connector_id, connector.connector_id)
        self.assertEqual(connector.federation_id, CONNECTOR_FEDERATION_ID)
        self.assertEqual(
            json.loads(connector.credentials_json),
            {"access_token": "access-secret"},
        )
        self.assertEqual(self.oauth_flow.exchanged_codes, ["authorization-code"])

        with self.assertRaises(FlowerError) as exc_info:
            control_handlers.complete_connector_oauth(
                request, get_current_account_info(), self.state
            )
        self.assertEqual(
            exc_info.exception.code, ApiErrorCode.INVALID_CONNECTOR_REQUEST
        )

    def test_connector_oauth_seeds_discovered_tool_permissions(self) -> None:
        """Store a grant for each initial tool and leave later READ tools disabled."""
        oauth_session_id, oauth_state = self._begin_connector_oauth()
        actions = [
            ActionDefinition("search", "Search messages", ActionAccess.READ, {}),
            ActionDefinition("send", "Send a message", ActionAccess.WRITE, {}),
        ]
        with patch.object(
            connector_registry, "discover_connector_actions", return_value=actions
        ) as discover:
            response = control_handlers.complete_connector_oauth(
                CompleteConnectorOAuthRequest(
                    oauth_session_id=oauth_session_id, code="code", state=oauth_state
                ),
                self.account_info,
                self.state,
            )
            discover.assert_called_once_with(
                "slack", {"access_token": "access-secret"}, {"workspace": "flower"}
            )
            connector_id = response.connector_id
            self.assertEqual(
                self.state.get_connector_tool_permissions([connector_id]),
                {connector_id: {"search": "allow_always", "send": "disabled"}},
            )

            discover.return_value = [
                *actions,
                ActionDefinition("list", "List channels", ActionAccess.READ, {}),
            ]
            listed = control_handlers.list_connector_tools(
                ListConnectorToolsRequest(connector_id=connector_id),
                self.account_info,
                self.state,
            )
            self.assertEqual(
                {tool.name: tool.permission for tool in listed.tools},
                {"search": "allow_always", "send": "disabled", "list": "disabled"},
            )

    def test_connector_oauth_discovery_failure(self) -> None:
        """Complete OAuth without grants when discovery fails."""
        oauth_session_id, oauth_state = self._begin_connector_oauth()
        recovered_tools = [
            ActionDefinition("search", "Search messages", ActionAccess.READ, {})
        ]
        with (
            patch.object(
                connector_registry,
                "discover_connector_actions",
                side_effect=[RuntimeError("access-secret"), recovered_tools],
            ),
            self.assertLogs("flwr", level="WARNING") as logs,
        ):
            response = control_handlers.complete_connector_oauth(
                CompleteConnectorOAuthRequest(
                    oauth_session_id=oauth_session_id, code="code", state=oauth_state
                ),
                self.account_info,
                self.state,
            )
            connector_id = response.connector_id
            listed = control_handlers.list_connector_tools(
                ListConnectorToolsRequest(connector_id=connector_id),
                self.account_info,
                self.state,
            )
        self.assertNotIn("access-secret", "\n".join(logs.output))
        self.assertEqual(
            self.state.get_connector_tool_permissions([connector_id]),
            {connector_id: {}},
        )
        self.assertEqual(
            [(tool.name, tool.permission) for tool in listed.tools],
            [("search", "disabled")],
        )

    @parameterized.expand(  # type: ignore[untyped-decorator]
        [CONNECTOR_FEDERATION_ID, "@bob/Fed-A"]
    )
    def test_list_and_disconnect_connectors_are_federation_scoped(
        self, requested_id: str
    ) -> None:
        """List and disconnect only the requested federation's connector."""
        first_id = self.state.create_connector(
            federation_id=CONNECTOR_FEDERATION_ID,
            connector_ref="slack",
            credentials_json='{"account":"first"}',
            config_json='{"display_name":"Slack · First"}',
            created_by=self.aid,
        )
        second_id = self.state.create_connector(
            federation_id=CONNECTOR_FEDERATION_ID,
            connector_ref="slack",
            credentials_json='{"account":"second"}',
            config_json='{"display_name":"Slack · Second"}',
            created_by=self.aid,
        )
        other_id = self.state.create_connector(
            federation_id=OTHER_CONNECTOR_FEDERATION_ID,
            connector_ref="slack",
            credentials_json='{"account":"other"}',
            config_json='{"display_name":"Slack · Other"}',
            created_by=self.aid,
        )
        assert first_id is not None
        assert second_id is not None
        assert other_id is not None

        response = control_handlers.list_connectors(
            ListConnectorsRequest(federation=requested_id),
            get_current_account_info(),
            self.state,
        )
        connected = [
            connector for connector in response.connectors if connector.connected
        ]
        self.assertEqual(
            [connector.connector_id for connector in connected],
            [first_id, second_id],
        )
        self.assertEqual(
            [connector.display_name for connector in connected],
            ["Slack · First", "Slack · Second"],
        )

        with self.assertRaises(FlowerError) as error:
            control_handlers.disconnect_connector(
                DisconnectConnectorRequest(federation=CONNECTOR_FEDERATION_ID),
                get_current_account_info(),
                self.state,
            )
        self.assertEqual(error.exception.code, ApiErrorCode.INVALID_CONNECTOR_REQUEST)
        with self.assertRaises(FlowerError) as error:
            control_handlers.disconnect_connector(
                DisconnectConnectorRequest(
                    connector_id=2**63,
                    federation=CONNECTOR_FEDERATION_ID,
                ),
                get_current_account_info(),
                self.state,
            )
        self.assertEqual(error.exception.code, ApiErrorCode.INVALID_CONNECTOR_REQUEST)
        control_handlers.disconnect_connector(
            DisconnectConnectorRequest(
                connector_id=first_id, federation=CONNECTOR_FEDERATION_ID
            ),
            get_current_account_info(),
            self.state,
        )

        self.assertIsNone(self.state.get_connector_by_id(first_id))
        self.assertIsNotNone(self.state.get_connector_by_id(second_id))
        control_handlers.disconnect_connector(
            DisconnectConnectorRequest(
                connector_id=second_id, federation=CONNECTOR_FEDERATION_ID
            ),
            get_current_account_info(),
            self.state,
        )
        self.assertIsNone(self.state.get_connector_by_id(second_id))
        self.assertIsNotNone(self.state.get_connector_by_id(other_id))

    def test_list_connectors_falls_back_for_connections_without_names(self) -> None:
        """Show the provider name for older connections without a saved name."""
        connector_id = self.state.create_connector(
            federation_id=CONNECTOR_FEDERATION_ID,
            connector_ref="slack",
            credentials_json="{}",
            config_json="{}",
            created_by=self.aid,
        )
        assert connector_id is not None
        response = control_handlers.list_connectors(
            ListConnectorsRequest(federation=CONNECTOR_FEDERATION_ID),
            get_current_account_info(),
            self.state,
        )
        self.assertEqual(response.connectors[0].display_name, "Slack")

    def test_connector_oauth_rejects_invalid_or_expired_session(self) -> None:
        """Reject invalid state and expired OAuth sessions before exchange."""
        oauth_session_id, _ = self._begin_connector_oauth()
        with self.assertRaises(FlowerError) as invalid_state:
            control_handlers.complete_connector_oauth(
                CompleteConnectorOAuthRequest(
                    oauth_session_id=oauth_session_id,
                    code="authorization-code",
                    state="wrong-state",
                ),
                get_current_account_info(),
                self.state,
            )

        expired = self.state.create_connector_oauth_session(
            oauth_session_id="expired-session",
            flwr_aid=self.aid,
            federation_id=CONNECTOR_FEDERATION_ID,
            connector_ref="slack",
            state="expected-state",
            redirect_uri="https://client.example/oauth/callback",
            pkce_verifier=None,
            expires_at=now() - timedelta(seconds=1),
        )
        assert expired is not None
        with self.assertRaises(FlowerError) as expired_session:
            control_handlers.complete_connector_oauth(
                CompleteConnectorOAuthRequest(
                    oauth_session_id=expired.oauth_session_id,
                    code="authorization-code",
                    state=expired.state,
                ),
                get_current_account_info(),
                self.state,
            )

        self.assertEqual(
            invalid_state.exception.code, ApiErrorCode.INVALID_CONNECTOR_REQUEST
        )
        self.assertEqual(
            expired_session.exception.code, ApiErrorCode.INVALID_CONNECTOR_REQUEST
        )
        self.assertEqual(self.oauth_flow.exchanged_codes, [])

    def test_connector_oauth_flow_failure_is_sanitized(self) -> None:
        """Hide authorization codes from OAuth flow failure errors."""
        self.oauth_flow.fail_exchange = True
        sensitive_code = "sensitive-authorization-code"
        oauth_session_id, oauth_state = self._begin_connector_oauth()
        with self.assertRaises(FlowerError) as exc_info:
            control_handlers.complete_connector_oauth(
                CompleteConnectorOAuthRequest(
                    oauth_session_id=oauth_session_id,
                    code=sensitive_code,
                    state=oauth_state,
                ),
                get_current_account_info(),
                self.state,
            )

        self.assertEqual(exc_info.exception.code, ApiErrorCode.CONNECTOR_FAILURE)
        self.assertNotIn(sensitive_code, exc_info.exception.message)

    def test_start_run_validates_and_binds_oauth_connectors(self) -> None:
        """Bind stored connectors and validate references without OAuth config."""
        connector_id = self.state.create_connector(
            federation_id=CONNECTOR_FEDERATION_ID,
            connector_ref="slack",
            credentials_json='{"access_token":"manual-token"}',
            config_json="{}",
            created_by=self.aid,
        )
        second_id = self.state.create_connector(
            federation_id=CONNECTOR_FEDERATION_ID,
            connector_ref="slack",
            credentials_json='{"account":"second"}',
            config_json="{}",
            created_by=self.aid,
        )
        assert connector_id is not None
        assert second_id is not None
        connector_ids = [connector_id, second_id]
        request = StartRunRequest(
            federation=CONNECTOR_FEDERATION_ID,
            connector_ids=[connector_id, connector_id],
        )
        request.fab.content = b"test FAB content with connector IDs"

        with (
            patch.dict(connector_registry.OAUTH_FLOWS, {}, clear=True),
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config",
                return_value={"tool": {"flwr": {"app": {}}}},
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers."
                "get_metadata_from_config",
                return_value=("flwr/demo", "1.0.0"),
            ),
        ):
            response = control_handlers.start_run(
                request,
                get_current_account_info(),
                self.state,
                source="unknown",
            )
            with self.assertRaises(FlowerError) as error:
                control_handlers.start_run(
                    StartRunRequest(
                        federation=CONNECTOR_FEDERATION_ID,
                        connector_refs=["slack"],
                    ),
                    get_current_account_info(),
                    self.state,
                    source="unknown",
                )
            with self.assertRaises(FlowerError) as duplicate_error:
                duplicate_request = StartRunRequest(
                    federation=CONNECTOR_FEDERATION_ID,
                    connector_ids=connector_ids,
                )
                duplicate_request.fab.content = b"test FAB content"
                control_handlers.start_run(
                    duplicate_request,
                    get_current_account_info(),
                    self.state,
                    source="unknown",
                )

        self.assertEqual(
            list(self.state.get_run_connector_ids(run_id=response.run_id)),
            [connector_id],
        )
        self.assertEqual(error.exception.code, ApiErrorCode.INVALID_CONNECTOR_REQUEST)
        self.assertEqual(
            duplicate_error.exception.code,
            ApiErrorCode.INVALID_CONNECTOR_REQUEST,
        )

    @parameterized.expand(  # type: ignore
        [
            ("unknown", 999, ApiErrorCode.CONNECTOR_NOT_FOUND),
            ("invalid", 0, ApiErrorCode.CONNECTOR_NOT_FOUND),
        ]
    )
    def test_start_run_rejects_unavailable_oauth_connector(
        self,
        _name: str,
        connector_id: int,
        expected_code: ApiErrorCode,
    ) -> None:
        """StartRun should reject invalid and unknown connector IDs."""
        request = StartRunRequest(
            federation=CONNECTOR_FEDERATION_ID, connector_ids=[connector_id]
        )

        with (self.assertRaises(FlowerError) as error,):
            control_handlers.start_run(
                request,
                get_current_account_info(),
                self.state,
                source="unknown",
            )

        self.assertEqual(error.exception.code, expected_code)
        self.assertEqual(list(self.state.get_run()), [])

    def test_start_run_defaults_to_account_simulation_federation(self) -> None:
        """Test StartRun uses the account default simulation federation."""
        self.account_info = replace(self.account_info, handle="test_account")
        shared_account_info.set(self.account_info)
        expected_federation_id = f"@test_account/{DEFAULT_FEDERATION_SIMULATION}"
        federation_manager = Mock(exists=Mock(side_effect=RuntimeError))
        self.state_factory.federation_manager = federation_manager
        self.state_factory.state_instance = None
        self.state = self.state_factory.state()

        with self.assertRaises(RuntimeError):
            control_handlers.start_run(
                StartRunRequest(),
                get_current_account_info(),
                self.state,
                source="unknown",
            )

        federation_manager.exists.assert_called_once_with(expected_federation_id)

    def test_start_run_uses_existing_series_id(self) -> None:
        """Test StartRun links the run to an existing run series."""
        fab_content = b"test FAB content with series ID"
        initial_run_id = self._create_dummy_run(self.aid)
        series_id = self.state.get_run(run_ids=[initial_run_id])[0].series_id
        shared_state = RecordDict({"shared": ConfigRecord({"value": "kept"})})
        initial_context = Context(
            run_id=initial_run_id,
            node_id=SUPERLINK_NODE_ID,
            node_config={"stale": "node-config"},
            state=shared_state,
            run_config={"existing": "context"},
            series_id=series_id,
        )
        self.state.set_run_series_context(series_id, initial_context)
        request = StartRunRequest(series_id=series_id, federation=NOOP_FEDERATION_ID)
        request.fab.hash_str = hashlib.sha256(fab_content).hexdigest()
        request.fab.content = fab_content

        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config"
            ) as mock_get_fab_config,
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_metadata_from_config"
            ) as mock_get_metadata_from_config,
        ):
            mock_get_fab_config.return_value = {"tool": {"flwr": {"app": {}}}}
            mock_get_metadata_from_config.return_value = ("flwr/demo", "v1.0.0")
            response = control_handlers.start_run(
                request,
                get_current_account_info(),
                self.state,
                source="unknown",
            )

        run = self.state.get_run(run_ids=[response.run_id])[0]
        run_context = self.state.get_run_series_context(series_id)

        self.assertEqual(response.series_id, series_id)
        self.assertEqual(run.series_id, series_id)
        assert run_context is not None
        self.assertIsNot(run_context, initial_context)
        self.assertEqual(run_context.run_id, response.run_id)
        self.assertEqual(run_context.node_id, SUPERLINK_NODE_ID)
        self.assertEqual(run_context.node_config, {})
        self.assertIs(run_context.state, shared_state)
        self.assertEqual(run_context.run_config, {})
        self.assertEqual(run_context.series_id, series_id)
        self.assertEqual(initial_context.run_id, initial_run_id)

    def test_start_run_creates_simulation_task(self) -> None:
        """A simulation run starts with a simulation task."""
        fab_content = b"test FAB content task type"
        request = StartRunRequest()
        request.fab.hash_str = hashlib.sha256(fab_content).hexdigest()
        request.fab.content = fab_content
        request.federation = NOOP_FEDERATION_ID

        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config"
            ) as mock_get_fab_config,
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_metadata_from_config"
            ) as mock_get_metadata_from_config,
            patch.object(
                self.state.federation_manager,
                "get_simulation_config",
                return_value=SimulationConfig(),
            ),
        ):
            mock_get_fab_config.return_value = {
                "tool": {"flwr": {"app": {"config": {"train": {"lr": 0.1}}}}}
            }
            mock_get_metadata_from_config.return_value = ("flwr/demo", "v1.0.0")
            response = control_handlers.start_run(
                request,
                get_current_account_info(),
                self.state,
                source="unknown",
            )

        runs = self.state.get_run(run_ids=[response.run_id])
        tasks = self.state.get_tasks()
        apps = self.state.list_apps(NOOP_FEDERATION_ID)

        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].primary_task_type, TaskType.SIMULATION)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].run_id, response.run_id)
        self.assertEqual(tasks[0].type, TaskType.SIMULATION)
        self.assertEqual(apps[0].app_type, TaskType.SERVER_APP)

    def test_start_run_raises_if_create_run_fails(self) -> None:
        """Test StartRun raises if the initial task cannot be created."""
        fab_content = b"test FAB content task failure"
        request = StartRunRequest()
        request.fab.hash_str = hashlib.sha256(fab_content).hexdigest()
        request.fab.content = fab_content
        request.federation = NOOP_FEDERATION_ID

        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config"
            ) as mock_get_fab_config,
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_metadata_from_config"
            ) as mock_get_metadata_from_config,
            patch.object(self.state, "create_run", return_value=0),
            self.assertRaises(FlowerError) as cm,
        ):
            mock_get_fab_config.return_value = {
                "tool": {"flwr": {"app": {"config": {"train": {"lr": 0.1}}}}}
            }
            mock_get_metadata_from_config.return_value = ("flwr/demo", "v1.0.0")
            control_handlers.start_run(
                request,
                get_current_account_info(),
                self.state,
                source="unknown",
            )

        self.assertEqual(cm.exception.code, ApiErrorCode.FAILED_TO_CREATE_RUN)

    def test_start_run_returns_note_for_remote_app(self) -> None:
        """Test StartRun includes the Hub compatibility note for remote apps."""
        request = StartRunRequest(
            app_spec="@anne-dev/simple-legacy-127",
            federation=NOOP_FEDERATION_ID,
        )

        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers._get_remote_fab",
                return_value=(
                    b"test FAB content 123456",
                    {"valid_license": ""},
                    "Using app version 0.1.0 because the latest published version "
                    "requires a newer Flower version.",
                ),
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config"
            ) as mock_get_fab_config,
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_metadata_from_config"
            ) as mock_get_metadata_from_config,
        ):
            mock_get_fab_config.return_value = {"tool": {"flwr": {"app": {}}}}
            mock_get_metadata_from_config.return_value = (
                "anne-dev/simple-legacy-127",
                "0.1.0",
            )
            response = control_handlers.start_run(
                request,
                get_current_account_info(),
                self.state,
                source="unknown",
            )

        assert response.HasField("note")
        assert response.note
        apps = self.state.list_apps(NOOP_FEDERATION_ID)
        fab_hash = hashlib.sha256(b"test FAB content 123456").hexdigest()
        self.assertEqual(
            [(app.app_id, app.fab_hash) for app in apps],
            [("@anne-dev/simple-legacy-127", fab_hash)],
        )
        self.assertTrue(apps[0].is_hub_app)

    def test_start_run_accepts_valid_nested_override_keys(self) -> None:
        """Test StartRun accepts valid dotted override keys from nested FAB config."""
        # Prepare
        fab_content = b"test FAB content 654321"
        fab_hash = hashlib.sha256(fab_content).hexdigest()
        request = StartRunRequest()
        request.fab.hash_str = fab_hash
        request.fab.content = fab_content
        request.federation = NOOP_FEDERATION_ID
        for key, value in user_config_to_proto(
            {"train.lr": 0.01, "train.epochs": 3}
        ).items():
            request.override_config[key].CopyFrom(value)

        # Execute
        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config"
            ) as mock_get_fab_config,
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_metadata_from_config"
            ) as mock_get_metadata_from_config,
        ):
            mock_get_fab_config.return_value = {
                "tool": {
                    "flwr": {"app": {"config": {"train": {"lr": 0.1, "epochs": 1}}}}
                }
            }
            mock_get_metadata_from_config.return_value = ("flwr/demo", "v1.0.0")
            response = control_handlers.start_run(
                request,
                get_current_account_info(),
                self.state,
                source="unknown",
            )
        runs = self.state.get_run(run_ids=[response.run_id])
        run_info = runs[0] if runs else None

        # Assert
        assert run_info is not None
        self.assertEqual(run_info.override_config["train.lr"], 0.01)
        self.assertEqual(run_info.override_config["train.epochs"], 3)

    def test_start_run_rejects_unknown_override_keys(self) -> None:
        """Test StartRun rejects override keys not present in FAB config."""
        # Prepare
        fab_content = b"test FAB content 123456"
        fab_hash = hashlib.sha256(fab_content).hexdigest()
        request = StartRunRequest()
        request.fab.hash_str = fab_hash
        request.fab.content = fab_content
        request.federation = NOOP_FEDERATION_ID
        for key, value in user_config_to_proto({"unknown.key": 10}).items():
            request.override_config[key].CopyFrom(value)

        # Execute/Assert
        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config"
            ) as mock_get_fab_config,
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_metadata_from_config"
            ) as mock_get_metadata_from_config,
            self.assertRaises(FlowerError) as cm,
        ):
            mock_get_fab_config.return_value = {
                "tool": {"flwr": {"app": {"config": {"train": {"lr": 0.1}}}}}
            }
            mock_get_metadata_from_config.return_value = ("flwr/demo", "v1.0.0")
            control_handlers.start_run(
                request,
                get_current_account_info(),
                self.state,
                source="unknown",
            )

        self.assertEqual(cm.exception.code, ApiErrorCode.INVALID_RUN_CONFIG)

    def test_start_run_denied_when_not_entitled(self) -> None:
        """Test StartRun raises when federation manager denies execution."""
        request = StartRunRequest()
        request.fab.hash_str = hashlib.sha256(b"test FAB content").hexdigest()
        request.fab.content = b"test FAB content"
        request.federation = NOOP_FEDERATION_ID

        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config"
            ) as mock_get_fab_config,
            patch.object(
                self.state.federation_manager,
                "can_execute",
                side_effect=EntitlementError(
                    "Start run denied for this account.",
                    public_details="Start run not permitted.",
                    entitlement_code=101,
                ),
            ),
            self.assertRaises(EntitlementError) as cm,
        ):
            mock_get_fab_config.return_value = {
                "tool": {"flwr": {"app": {"config": {"train": {"lr": 0.1}}}}}
            }
            control_handlers.start_run(
                request,
                get_current_account_info(),
                self.state,
                source="unknown",
            )

        self.assertEqual(cm.exception.code, ApiErrorCode.ENTITLEMENT_ERROR)
        self.assertEqual(cm.exception.public_details, "Start run not permitted.")
        self.assertEqual(cm.exception.entitlement_code, 101)

    @parameterized.expand(
        [
            (RunTime.DEPLOYMENT, False, NOOP_FEDERATION_ID, NOOP_FEDERATION_ID),
            (RunTime.SIMULATION, True, NOOP_FEDERATION_ID, NOOP_FEDERATION_ID),
            (RunTime.DEPLOYMENT, False, "@Team/MyProject", "@Team/myproject"),
        ]
    )  # type: ignore
    def test_start_run_calls_can_execute_with_expected_args(
        self,
        expected_runtime: RunTime,
        simulation: bool,
        requested_id: str,
        stored_id: str,
    ) -> None:
        """Test StartRun calls can_execute with correct runtime in StartRunContext."""
        fab_content = b"test FAB content 777"
        request = StartRunRequest()
        request.fab.hash_str = hashlib.sha256(fab_content).hexdigest()
        request.fab.content = fab_content
        request.federation = requested_id

        sim_cfg = SimulationConfig() if simulation else None

        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config"
            ) as mock_get_fab_config,
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_metadata_from_config"
            ) as mock_get_metadata_from_config,
            patch.object(
                self.state.federation_manager,
                "can_execute",
                return_value=None,
            ) as mock_can_execute,
            patch.object(
                self.state.federation_manager,
                "get_simulation_config",
                return_value=sim_cfg,
            ),
        ):
            mock_get_fab_config.return_value = {
                "tool": {"flwr": {"app": {"config": {"train": {"lr": 0.1}}}}}
            }
            mock_get_metadata_from_config.return_value = ("flwr/demo", "v1.0.0")
            response = control_handlers.start_run(
                request,
                get_current_account_info(),
                self.state,
                source="unknown",
            )

        manager = cast(Mock, self.state.federation_manager)
        manager.exists.assert_called_once_with(stored_id)
        manager.has_member.assert_called_once_with(self.aid, stored_id)
        self.assertEqual(response.federation, stored_id)
        self.assertEqual(self.state.list_apps(stored_id)[0].app_id, "@flwr/demo")
        mock_can_execute.assert_called_once_with(
            self.aid,
            ActionType.START_RUN,
            StartRunContext(federation_id=stored_id, runtime=expected_runtime),
        )

    def test_list_run_series_preserves_namespace_case(self) -> None:
        """A mixed-case slug must not select another namespace's series."""
        self._create_dummy_run_series(1, federation_id="@Team/myproject")
        self._create_dummy_run_series(2, federation_id="@team/myproject")
        response = control_handlers.list_run_series(
            ListRunSeriesRequest(federation_id="@Team/MyProject"),
            self.account_info,
            self.state,
        )
        self.assertEqual([entry.series_id for entry in response.entries], [1])

    def test_list_run_series_filters_by_federation(self) -> None:
        """Test ListRunSeries filters by an explicit federation."""
        # Prepare
        self._create_dummy_run_series(1, federation_id=NOOP_FEDERATION_ID)
        self._create_dummy_run_series(2, federation_id="@me/other")

        # Execute
        response = control_handlers.list_run_series(
            ListRunSeriesRequest(federation_id=NOOP_FEDERATION_ID),
            get_current_account_info(),
            self.state,
        )

        # Assert
        self.assertEqual([entry.series_id for entry in response.entries], [1])

    def test_list_run_series_filters_by_agent_status(self) -> None:
        """Test ListRunSeries can return only agent or non-agent series."""
        self._create_dummy_run_series(1)
        cast(Any, self.state).agent_run_series_ids.add(1)
        self._create_dummy_run_series(2)

        agent_response = control_handlers.list_run_series(
            ListRunSeriesRequest(is_agent=True), get_current_account_info(), self.state
        )
        non_agent_response = control_handlers.list_run_series(
            ListRunSeriesRequest(is_agent=False), get_current_account_info(), self.state
        )

        self.assertEqual([entry.series_id for entry in agent_response.entries], [1])
        self.assertEqual([entry.series_id for entry in non_agent_response.entries], [2])

    def test_get_run_series_returns_context_and_runs(self) -> None:
        """Test GetRunSeries returns its context and runs."""
        # Prepare
        series_id = 10
        run_id = self._create_dummy_run(self.aid)
        self._create_dummy_run_series(series_id, run_ids=[run_id])
        shared_context = Context(
            run_id=0,
            node_id=SUPERLINK_NODE_ID,
            node_config={},
            state=RecordDict(),
            run_config={},
            series_id=series_id,
        )
        self.state.set_run_series_context(series_id, shared_context)

        # Execute
        response = control_handlers.get_run_series(
            GetRunSeriesRequest(series_id=series_id),
            get_current_account_info(),
            self.state,
        )

        # Assert
        self.assertEqual(response.series.series_id, series_id)
        self.assertEqual(response.series.last_run_status.status, Status.PENDING)
        self.assertTrue(response.HasField("context"))
        self.assertEqual(response.context.series_id, series_id)
        self.assertEqual(len(response.runs), 1)
        self.assertEqual(response.runs[0].run_id, run_id)
        self.assertTrue(response.runs[0].pending_at)
        self.assertFalse(response.runs[0].starting_at)
        self.assertFalse(response.runs[0].running_at)
        self.assertFalse(response.runs[0].finished_at)

    def test_get_run_series_raises_for_unknown_series(self) -> None:
        """Test GetRunSeries raises for unknown RunSeries IDs."""
        # Prepare
        Mock()

        # Execute/Assert
        with self.assertRaises(FlowerError) as cm:
            control_handlers.get_run_series(
                GetRunSeriesRequest(series_id=999),
                get_current_account_info(),
                self.state,
            )

        self.assertEqual(cm.exception.code, ApiErrorCode.RUN_SERIES_ID_NOT_FOUND)

    @parameterized.expand(
        [
            (
                None,
                False,
                public_key_to_bytes(generate_key_pairs()[1]),
            ),  # PASSES, true EC keys used once
            (
                ApiErrorCode.PUBLIC_KEY_ALREADY_IN_USE,
                True,
                public_key_to_bytes(generate_key_pairs()[1]),
            ),  # FAILS, true EC keys but already in use
            (
                ApiErrorCode.PUBLIC_KEY_NOT_VALID,
                False,
                os.urandom(32),
            ),  # FAILS, fake EC keys
        ]
    )  # type: ignore
    def test_create_node_cli(
        self, expected_code: ApiErrorCode | None, pre_register_key: bool, pub_key: bytes
    ) -> None:
        """Register a SuperNode through the shared handler."""
        # Prepare
        if pre_register_key:
            self.state.create_node(
                owner_aid="fake_aid",
                owner_name="fake_name",
                public_key=pub_key,
                heartbeat_interval=10,
            )

        # Execute
        name = "London SuperNode"
        location = "37.4056,-122.0775"
        req = RegisterNodeRequest(public_key=pub_key, location=location, name=name)
        Mock()
        if expected_code is not None:
            with self.assertRaises(FlowerError) as cm:
                control_handlers.register_node(
                    req, get_current_account_info(), self.state
                )
            self.assertEqual(cm.exception.code, expected_code)
        else:
            response = control_handlers.register_node(
                req, get_current_account_info(), self.state
            )
            assert response.node_id
            node = self.state.get_node_info(node_ids=[response.node_id])[0]
            self.assertEqual(node.location, location)
            self.assertEqual(node.name, name)

    def test_register_node_denied_when_not_entitled(self) -> None:
        """Test RegisterNode raises when federation manager denies execution."""
        req = RegisterNodeRequest(
            public_key=public_key_to_bytes(generate_key_pairs()[1])
        )
        Mock()

        with (
            patch.object(self.state, "create_node") as mock_create_node,
            patch.object(
                self.state.federation_manager,
                "can_execute",
                side_effect=EntitlementError(
                    "Register node denied for this account.",
                    public_details="Register node not permitted.",
                    entitlement_code=102,
                ),
            ),
            self.assertRaises(EntitlementError) as cm,
        ):
            control_handlers.register_node(req, get_current_account_info(), self.state)

        self.assertEqual(cm.exception.code, ApiErrorCode.ENTITLEMENT_ERROR)
        self.assertEqual(cm.exception.public_details, "Register node not permitted.")
        self.assertEqual(cm.exception.entitlement_code, 102)
        mock_create_node.assert_not_called()

    def test_register_node_calls_can_execute_with_expected_args(self) -> None:
        """Test RegisterNode calls can_execute with register action."""
        req = RegisterNodeRequest(
            public_key=public_key_to_bytes(generate_key_pairs()[1])
        )

        with patch.object(
            self.state.federation_manager,
            "can_execute",
            return_value=None,
        ) as mock_can_execute:
            _ = control_handlers.register_node(
                req, get_current_account_info(), self.state
            )

        mock_can_execute.assert_called_once_with(
            self.aid,
            ActionType.REGISTER_SUPERNODE,
            RegisterSupernodeContext(),
        )

    def test_register_node_rejects_invalid_location(self) -> None:
        """Test RegisterNode rejects an invalid location."""
        req = RegisterNodeRequest(
            public_key=public_key_to_bytes(generate_key_pairs()[1]),
            location="nan,inf",
        )

        with self.assertRaises(FlowerError) as cm:
            control_handlers.register_node(req, get_current_account_info(), self.state)

        self.assertEqual(cm.exception.code, ApiErrorCode.INVALID_SUPERNODE_LOCATION)

    @parameterized.expand(
        [
            (True,),  # PASSES, uses registered node ID
            (False),  # FAILS, uses unregistered node ID
        ]
    )  # type: ignore
    def test_delete_node_cli(self, real_node_id: bool) -> None:
        """Unregister a SuperNode through the shared handler."""
        # Prepare
        pub_key = public_key_to_bytes(generate_key_pairs()[1])
        node_id = self.state.create_node(
            owner_aid=self.aid,
            owner_name="fake_name",
            public_key=pub_key,
            heartbeat_interval=10,
        )

        # Execute
        req = UnregisterNodeRequest(node_id=node_id if real_node_id else node_id + 1)
        Mock()
        if not real_node_id:
            with self.assertRaises(FlowerError) as cm:
                control_handlers.unregister_node(
                    req, get_current_account_info(), self.state
                )
            self.assertEqual(cm.exception.code, ApiErrorCode.NODE_NOT_FOUND)
        else:
            control_handlers.unregister_node(
                req, get_current_account_info(), self.state
            )

    @parameterized.expand(
        [
            ("fake_aid", True),  # One NodeId is retrieved
            ("another_fake_aid", False),  # Zero NodeId are retrieved
        ]
    )  # type: ignore
    def test_list_nodes_cli(self, flwr_aid_retrieving: str, expected: bool) -> None:
        """List SuperNodes owned by the account."""
        # Prepare
        pub_key = public_key_to_bytes(generate_key_pairs()[1])
        node_id = self.state.create_node(
            owner_aid="fake_aid",
            owner_name="fake_name",
            public_key=pub_key,
            heartbeat_interval=10,
        )

        # Execute
        with patch(
            f"{__name__}.get_current_account_info",
            return_value=AuthenticatedUser(user_id=flwr_aid_retrieving),
        ):
            res: ListNodesResponse = control_handlers.list_nodes(
                ListNodesRequest(), get_current_account_info(), self.state
            )

        # Assert
        if expected:
            self.assertEqual(len(res.nodes_info), 1)
            self.assertEqual(res.nodes_info[0].node_id, node_id)
            self.assertEqual(res.nodes_info[0].owner_aid, "fake_aid")
            self.assertEqual(res.nodes_info[0].public_key, pub_key)
        else:
            self.assertEqual(len(res.nodes_info), 0)

    def test_show_federation(self) -> None:
        """Show federation details through the shared handler."""
        # Prepare
        request = ShowFederationRequest(federation_name=NOOP_FEDERATION_ID)
        details = self.state.federation_manager.get_details(NOOP_FEDERATION_ID)
        details.member_count = 7

        # Execute
        with patch.object(
            self.state.federation_manager, "get_details", return_value=details
        ):
            response: ShowFederationResponse = control_handlers.show_federation(
                request, get_current_account_info(), self.state
            )
        retrieved_timestamp = datetime.fromisoformat(response.now).timestamp()

        # Assert
        self.assertAlmostEqual(retrieved_timestamp, now().timestamp(), delta=1e-1)
        self.assertEqual(response.federation.name, NOOP_FEDERATION_ID)
        self.assertFalse(response.federation.simulation)
        self.assertFalse(response.federation.can_invite_members)
        self.assertFalse(response.federation.can_add_supernodes)
        self.assertEqual(response.federation.member_count, 7)

    def test_show_federation_falls_back_to_preview_size(self) -> None:
        """Test ShowFederation derives a count when the manager omits one."""
        details = self.state.federation_manager.get_details(NOOP_FEDERATION_ID)
        details.member_count = None

        with patch.object(
            self.state.federation_manager, "get_details", return_value=details
        ):
            response = control_handlers.show_federation(
                ShowFederationRequest(federation_name=NOOP_FEDERATION_ID),
                get_current_account_info(),
                self.state,
            )

        self.assertEqual(response.federation.member_count, len(details.members))

    def test_list_federations_includes_summary_fields(self) -> None:
        """Test ListFederations surfaces federation summary fields."""
        objectstore_factory = Mock(store=Mock(return_value=self.store))
        state = LinkStateFactory(
            FLWR_IN_MEMORY_DB_NAME,
            NoOpFederationManager(simulation=True),
            objectstore_factory,
        ).state()

        response: ListFederationsResponse = control_handlers.list_federations(
            ListFederationsRequest(), get_current_account_info(), state
        )

        self.assertEqual(len(response.federations), 1)
        self.assertEqual(len(response.federations[0].members), 1)
        self.assertEqual(
            response.federations[0].members[0].account.name, NOOP_ACCOUNT_NAME
        )
        self.assertEqual(response.federations[0].members[0].account.id, NOOP_FLWR_AID)
        self.assertEqual(response.federations[0].members[0].role, "owner")
        self.assertEqual(response.federations[0].member_count, 1)
        self.assertTrue(response.federations[0].simulation)
        self.assertFalse(response.federations[0].can_invite_members)
        self.assertFalse(response.federations[0].can_add_supernodes)

    @parameterized.expand(
        [
            (handle, name)
            for handle in [None, NOOP_ACCOUNT_NAME]
            for name in ["test-federation", "2_demo+c++", "a" * 40]
        ]
    )  # type: ignore[untyped-decorator]
    def test_create_federation_success(self, handle: str | None, name: str) -> None:
        """Test CreateFederation succeeds when federation_manager.create_federation
        works."""
        # Prepare
        description = "A test federation"
        expected_fed_id = f"@{NOOP_ACCOUNT_NAME}/{name}"
        request = CreateFederationRequest(
            federation_name=name,
            description=description,
            simulation=True,
        )
        if handle is not None:
            request.handle = handle
        request = CreateFederationRequest.FromString(request.SerializeToString())
        self.assertEqual(request.HasField("handle"), handle is not None)
        mock_members = [
            Member(account=Account(id=self.aid), role="owner"),
        ]
        mock_federation = SimpleNamespace(
            id=expected_fed_id,
            description=description,
            members=mock_members,
            member_count=7,
            simulation=True,
            can_invite_members=True,
            can_add_supernodes=True,
        )
        manager_calls = Mock()

        # Execute
        with (
            patch.object(
                self.state.federation_manager,
                "can_execute",
                return_value=None,
            ) as mock_can_execute,
            patch.object(
                self.state.federation_manager,
                "ensure_default_federations_exist",
                return_value=None,
            ) as mock_ensure_default_federations_exist,
            patch.object(
                self.state.federation_manager,
                "create_federation",
                return_value=mock_federation,
            ) as mock_create,
        ):
            manager_calls.attach_mock(mock_can_execute, "can_execute")
            manager_calls.attach_mock(mock_create, "create_federation")
            response = control_handlers.create_federation(
                request, get_current_account_info(), self.state
            )

        # Assert
        mock_can_execute.assert_called_once_with(
            self.aid,
            ActionType.CREATE_FEDERATION,
            CreateFederationContext(
                federation_id=expected_fed_id,
                runtime=RunTime.SIMULATION,
                visibility="private",
            ),
        )
        mock_ensure_default_federations_exist.assert_called_once_with(
            flwr_aid=self.aid,
        )
        mock_create.assert_called_once_with(
            federation_id=expected_fed_id,
            description=description,
            flwr_aid=self.aid,
            simulation=True,
        )
        self.assertEqual(response.federation.name, expected_fed_id)
        self.assertEqual(response.federation.description, description)
        self.assertEqual(len(response.federation.members), 1)
        self.assertEqual(response.federation.members[0].account.id, self.aid)
        self.assertEqual(response.federation.members[0].role, "owner")
        self.assertEqual(response.federation.member_count, 7)
        self.assertTrue(response.federation.simulation)
        self.assertTrue(response.federation.can_invite_members)
        self.assertTrue(response.federation.can_add_supernodes)

    def test_create_federation_fails_on_manager_error(self) -> None:
        """Test CreateFederation raises when federation_manager.create_federation
        raises."""
        # Prepare
        name = "test-federation"
        description = "A test federation"
        request = CreateFederationRequest(
            federation_name=name,
            description=description,
        )
        Mock()

        # Execute & Assert
        with self.assertRaises(FlowerError):
            control_handlers.create_federation(
                request, get_current_account_info(), self.state
            )

    def test_create_federation_denied_when_not_entitled(self) -> None:
        """Test CreateFederation raises when federation manager denies execution."""
        request = CreateFederationRequest(
            federation_name="test-federation",
            description="A test federation",
            simulation=False,
        )
        Mock()

        with (
            patch.object(
                self.state.federation_manager,
                "can_execute",
                side_effect=EntitlementError(
                    "Create federation denied for this account.",
                    public_details="Create federation not permitted.",
                    entitlement_code=103,
                ),
            ),
            self.assertRaises(EntitlementError) as cm,
        ):
            control_handlers.create_federation(
                request, get_current_account_info(), self.state
            )

        self.assertEqual(cm.exception.code, ApiErrorCode.ENTITLEMENT_ERROR)
        self.assertEqual(
            cm.exception.public_details, "Create federation not permitted."
        )
        self.assertEqual(cm.exception.entitlement_code, 103)

    @parameterized.expand(  # type: ignore[untyped-decorator]
        ["team", "Team_01-test", "t" * 100]
    )
    def test_create_federation_dispatches_namespace_policy(self, handle: str) -> None:
        """Custom managers receive the actor and selected namespace together."""
        manager = cast(Mock, self.state.federation_manager)
        federation = SimpleNamespace(
            id=f"@{handle}/demo",
            description="Team federation",
            members=[],
            member_count=0,
            simulation=True,
            can_invite_members=True,
            can_add_supernodes=True,
        )
        request = CreateFederationRequest(
            federation_name="demo",
            description="Team federation",
            simulation=True,
            handle=handle,
        )
        request = CreateFederationRequest.FromString(request.SerializeToString())
        self.assertTrue(request.HasField("handle"))
        with patch.object(
            manager, "create_federation", return_value=federation
        ) as create:
            response = control_handlers.create_federation(
                request,
                get_current_account_info(),
                self.state,
            )

        create.assert_called_once_with(
            flwr_aid=self.aid,
            federation_id=f"@{handle}/demo",
            description="Team federation",
            simulation=True,
        )
        manager.can_execute.assert_called_once_with(
            self.aid,
            ActionType.CREATE_FEDERATION,
            CreateFederationContext(
                federation_id=f"@{handle}/demo",
                runtime=RunTime.SIMULATION,
                visibility="private",
            ),
        )
        self.assertEqual(response.federation.name, f"@{handle}/demo")

    @parameterized.expand(
        [
            "",
            "@owner",
            "owner/name",
            "two words",
            "x\n",
            "x\x00",
            "x\u200b",
            "team.name",
            "team:name",
            "téam",
        ]
    )  # type: ignore[untyped-decorator]
    def test_create_federation_rejects_malformed_handle(self, handle: str) -> None:
        """Reject malformed selectors before initializing or creating federations."""
        with self.assertRaises(FlowerError) as error:
            control_handlers.create_federation(
                CreateFederationRequest(federation_name="demo", handle=handle),
                get_current_account_info(),
                self.state,
            )

        self.assertEqual(error.exception.code, ApiErrorCode.INVALID_FEDERATION_NAME)
        manager = cast(Mock, self.state.federation_manager)
        manager.ensure_default_federations_exist.assert_not_called()
        manager.create_federation.assert_not_called()

    @parameterized.expand(  # type: ignore[untyped-decorator]
        ["Invalid Federation Name!", "café", "a" * 41, "a/b", "myProject"]
    )
    def test_create_federation_raises_on_invalid_name(self, name: str) -> None:
        """Test CreateFederation raises when federation name is invalid."""
        request = CreateFederationRequest(
            federation_name=name,
            description="A test federation with invalid name",
            simulation=False,
        )
        with self.assertRaises(FlowerError) as cm:
            control_handlers.create_federation(
                request, get_current_account_info(), self.state
            )

        self.assertEqual(cm.exception.code, ApiErrorCode.INVALID_FEDERATION_NAME)

    @parameterized.expand(  # type: ignore[untyped-decorator]
        ["@Team/\u212a", "@Team/a/b", "@Team/" + "a" * 41]
    )
    def test_archive_rejects_invalid_space_id(self, space_id: str) -> None:
        """An invalid slug must never select an existing Space."""
        with self.assertRaises(FlowerError) as error:
            control_handlers.archive_federation(
                ArchiveFederationRequest(federation_name=space_id),
                self.account_info,
                self.state,
            )
        self.assertEqual(error.exception.code, ApiErrorCode.INVALID_FEDERATION_NAME)
        cast(Mock, self.state.federation_manager).archive_federation.assert_not_called()

    def test_archive_federation_fails_on_manager_error(self) -> None:
        """Test ArchiveFederation raises when federation_manager.archive_federation
        raises."""
        # Prepare
        federation_id = "@me/fed"
        request = ArchiveFederationRequest(federation_name=federation_id)
        Mock()

        # Execute & Assert
        with self.assertRaises(FlowerError):
            control_handlers.archive_federation(
                request, get_current_account_info(), self.state
            )

    @parameterized.expand(["@me/fed", "@me/Fed"])  # type: ignore[untyped-decorator]
    def test_archive_federation_stops_active_runs(self, requested_id: str) -> None:
        """Test ArchiveFederation stops unfinished runs in the stored federation."""
        request = ArchiveFederationRequest(federation_name=requested_id)
        # Create an unfinished run in the federation and give it a live token,
        # matching the state that StopRun would normally have to clean up.
        run_id = self.state.create_run(
            "flwr/demo",
            "v0.0.1",
            "hash123",
            {},
            "@me/fed",
            None,
            self.aid,
            TaskType.SERVER_APP,
        )

        with patch.object(
            self.state.federation_manager,
            "archive_federation",
            return_value=None,
        ) as archive:
            response = control_handlers.archive_federation(
                request, get_current_account_info(), self.state
            )

        archive.assert_called_once_with(flwr_aid=self.aid, federation_id="@me/fed")
        # Archiving should reuse the same stop-run cleanup path as StopRun.
        run = self.state.get_run(run_ids=[run_id])[0]
        self.assertEqual(run.status, RunStatus(Status.FINISHED, SubStatus.STOPPED, ""))
        self.store.delete_objects_in_run.assert_called_once_with(run_id)
        self.assertIsInstance(response, ArchiveFederationResponse)

    def test_remove_account_from_federation_stops_removed_account_runs(self) -> None:
        """Test removing an account stops that account's unfinished federation runs."""
        request = RemoveAccountFromFederationRequest(
            federation_name="@me/fed",
            account_name="target-account",
        )
        target_flwr_aid = "target-aid"
        run_id = self.state.create_run(
            "flwr/demo",
            "v0.0.1",
            "hash123",
            {},
            "@me/fed",
            None,
            target_flwr_aid,
            TaskType.SERVER_APP,
        )

        with patch.object(
            self.state.federation_manager,
            "remove_account",
            return_value=target_flwr_aid,
        ):
            response = control_handlers.remove_account_from_federation(
                request, get_current_account_info(), self.state
            )

        run = self.state.get_run(run_ids=[run_id])[0]
        self.assertEqual(run.status, RunStatus(Status.FINISHED, SubStatus.STOPPED, ""))
        self.store.delete_objects_in_run.assert_called_once_with(run_id)
        self.assertIsInstance(response, RemoveAccountFromFederationResponse)


class TestControlHandlersInvitations(unittest.TestCase):
    """Unit tests for invitation handler success paths."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.flwr_aid = "test-flwr-aid"
        self.account_name = "test-account"
        self.state = Mock()
        self.state.federation_manager = Mock()
        self.get_current_account_info_patcher = patch(
            f"{__name__}.get_current_account_info",
            return_value=AuthenticatedUser(
                user_id=self.flwr_aid, handle=self.account_name
            ),
        )
        self.get_current_account_info_patcher.start()
        self.addCleanup(self.get_current_account_info_patcher.stop)

    def test_create_invitation_success(self) -> None:
        """Test CreateInvitation success path."""
        request = CreateInvitationRequest(
            invitee_account_name="invitee-aid",
            federation_name="@me/fed",
        )
        Mock()
        self.state.federation_manager.can_execute.return_value = None
        self.state.federation_manager.get_simulation_config.return_value = None

        response = control_handlers.create_invitation(
            request, get_current_account_info(), self.state
        )

        self.state.federation_manager.ensure_default_federations_exist.assert_called_once_with(
            flwr_aid=self.flwr_aid
        )
        self.state.federation_manager.can_execute.assert_called_once_with(
            flwr_aid=self.flwr_aid,
            action=ActionType.CREATE_INVITATION,
            context=CreateInvitationContext(
                federation_id="@me/fed",
                invitee_account_name="invitee-aid",
                runtime=RunTime.DEPLOYMENT,
            ),
        )
        self.state.federation_manager.create_invitation.assert_called_once_with(
            flwr_aid=self.flwr_aid,
            federation_id="@me/fed",
            invitee_account_name="invitee-aid",
        )
        self.assertIsInstance(response, CreateInvitationResponse)

    def test_create_invitation_denied_when_not_permitted(self) -> None:
        """Test CreateInvitation raises when can_execute returns False."""
        request = CreateInvitationRequest(
            invitee_account_name="invitee-aid",
            federation_name="@me/fed",
        )
        Mock()
        self.state.federation_manager.can_execute.side_effect = EntitlementError(
            "Create invitation denied for this account.",
            public_details="Create invitation not permitted.",
            entitlement_code=104,
        )

        with self.assertRaises(EntitlementError) as cm:
            control_handlers.create_invitation(
                request, get_current_account_info(), self.state
            )

        self.assertEqual(cm.exception.code, ApiErrorCode.ENTITLEMENT_ERROR)
        self.assertEqual(
            cm.exception.public_details, "Create invitation not permitted."
        )
        self.assertEqual(cm.exception.entitlement_code, 104)
        self.state.federation_manager.create_invitation.assert_not_called()

    @parameterized.expand(["@me/fed", "@me/Fed"])  # type: ignore[untyped-decorator]
    def test_accept_invitation_success(self, requested_id: str) -> None:
        """Test AcceptInvitation uses the stored ID throughout."""
        request = AcceptInvitationRequest(federation_name=requested_id)
        self.state.federation_manager.can_execute.return_value = None
        self.state.federation_manager.get_simulation_config.return_value = None

        response = control_handlers.accept_invitation(
            request, get_current_account_info(), self.state
        )

        self.state.federation_manager.can_execute.assert_called_once_with(
            flwr_aid=self.flwr_aid,
            action=ActionType.ACCEPT_INVITATION,
            context=AcceptInvitationContext(
                federation_id="@me/fed",
                runtime=RunTime.DEPLOYMENT,
            ),
        )
        self.state.federation_manager.accept_invitation.assert_called_once_with(
            flwr_aid=self.flwr_aid,
            federation_id="@me/fed",
        )
        self.assertIsInstance(response, AcceptInvitationResponse)

    def test_accept_invitation_denied_when_not_permitted(self) -> None:
        """Test AcceptInvitation raises when can_execute returns False."""
        request = AcceptInvitationRequest(federation_name="@me/fed")
        Mock()
        self.state.federation_manager.can_execute.side_effect = EntitlementError(
            "Accept invitation denied for this account.",
            public_details="Accept invitation not permitted.",
            entitlement_code=105,
        )

        with self.assertRaises(EntitlementError) as cm:
            control_handlers.accept_invitation(
                request, get_current_account_info(), self.state
            )

        self.assertEqual(cm.exception.code, ApiErrorCode.ENTITLEMENT_ERROR)
        self.assertEqual(
            cm.exception.public_details, "Accept invitation not permitted."
        )
        self.assertEqual(cm.exception.entitlement_code, 105)
        self.state.federation_manager.accept_invitation.assert_not_called()


class TestControlHandlersAuth(unittest.TestCase):
    """Test Control handlers with account and federation authorization."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.state_factory = LinkStateFactory(
            FLWR_IN_MEMORY_DB_NAME, NoOpFederationManager(), Mock()
        )
        self.state = self.state_factory.state()
        self.state.create_space(space_id=NOOP_FEDERATION_ID, participants=[])

    def _create_dummy_run(self, flwr_aid: str | None) -> int:
        return self.state.create_run(
            "flwr/demo",
            "v0.0.1",
            "hash123",
            {},
            NOOP_FEDERATION_ID,
            None,
            flwr_aid,
            TaskType.SERVER_APP,
        )

    def make_context(self) -> MagicMock:
        """Create a mock context."""
        ctx = MagicMock()
        ctx.is_active.return_value = False
        return ctx

    def test_streamlogs_auth_unsuccessful_when_not_federation_member(self) -> None:
        """Test StreamLogs raises when requester is not a federation member."""
        run_id = self._create_dummy_run("run-owner")
        request = StreamLogsRequest(run_id=run_id, after_timestamp=0)
        ctx = self.make_context()

        with (
            patch(
                f"{__name__}.get_current_account_info",
                return_value=AuthenticatedUser(user_id="user-123"),
            ),
            patch.object(
                self.state.federation_manager,
                "can_access_run_space",
                return_value=False,
            ),
        ):
            with self.assertRaises(FlowerError) as cm:
                control_handlers.stream_logs(
                    request, get_current_account_info(), self.state, ctx.is_active
                )
            self.assertEqual(cm.exception.code, ApiErrorCode.FEDERATION_NOT_FOUND)

    def test_streamlogs_auth_successful(self) -> None:
        """Test StreamLogs succeeds for a federation member."""
        run_id = 789
        request = StreamLogsRequest(run_id=run_id, after_timestamp=0)
        ctx = self.make_context()
        ctx.is_active.return_value = True
        mock_get_run = Mock()
        mock_run = Mock(
            space_id=NOOP_FEDERATION_ID,
            primary_task_id=456,
            status=RunStatus(Status.FINISHED, SubStatus.COMPLETED, ""),
        )
        mock_get_run.return_value = [mock_run]
        mock_get_task_log = Mock(return_value=("log1", 1.0))

        # Execute & Assert
        with (
            patch.object(self.state, "get_task_log", new=mock_get_task_log),
            patch.object(self.state, "get_run", new=mock_get_run),
            patch.object(
                self.state.federation_manager, "can_access_run_space", return_value=True
            ),
            patch(
                f"{__name__}.get_current_account_info",
                return_value=AuthenticatedUser(user_id="user-123"),
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers"
                ".extensions.notify_result_delivered"
            ) as notify_result_delivered,
        ):
            gen = control_handlers.stream_logs(
                request, get_current_account_info(), self.state, ctx.is_active
            )
            msgs = list(gen)
            mock_get_run.assert_called_with(run_ids=[run_id])
            mock_get_task_log.assert_called_once_with(456, 1e-06)
            notify_result_delivered.assert_called_once_with(
                mock_run, "user-123", RESULT_DELIVERY_CHANNEL_LOGS
            )
            self.assertEqual(len(msgs), 1)
            self.assertIsInstance(msgs[0], StreamLogsResponse)
            self.assertEqual(msgs[0].log_output, "log1")
            self.assertEqual(msgs[0].latest_timestamp, 1.0)

    def test_streamlogs_stops_when_client_is_inactive(self) -> None:
        """Test StreamLogs stops when the client disconnects."""
        run_id = 789
        request = StreamLogsRequest(run_id=run_id, after_timestamp=0)
        ctx = self.make_context()
        mock_run = Mock(
            space_id=NOOP_FEDERATION_ID,
            primary_task_id=456,
            status=RunStatus(Status.RUNNING, "", ""),
        )

        with (
            patch.object(self.state, "get_run", return_value=[mock_run]),
            patch.object(
                self.state.federation_manager, "can_access_run_space", return_value=True
            ),
            patch(
                f"{__name__}.get_current_account_info",
                return_value=AuthenticatedUser(user_id="user-123"),
            ),
        ):
            msgs = list(
                control_handlers.stream_logs(
                    request, get_current_account_info(), self.state, ctx.is_active
                )
            )

        self.assertEqual(msgs, [])
        ctx.is_active.assert_called_once_with()

    def test_streamrunevents_returns_only_primary_task_events(self) -> None:
        """Return only events produced by the run's primary task."""
        # Prepare
        run_id = 789
        request = StreamRunEventsRequest(run_id=run_id, after_task_event_id=4)
        ctx = self.make_context()
        ctx.is_active.return_value = True
        mock_run = Mock(
            space_id=NOOP_FEDERATION_ID,
            primary_task_id=123,
            status=RunStatus(Status.FINISHED, SubStatus.COMPLETED, ""),
            primary_task_type=TaskType.SERVER_APP,
        )
        event = TaskEvent(
            id=6,
            run_id=run_id,
            task_id=123,
            event="response.completed",
            data='{"type":"response.completed"}',
        )
        mock_get_task_events = Mock(return_value=[event])

        # Execute
        with (
            patch.object(self.state, "get_run", return_value=[mock_run]),
            patch.object(self.state, "get_task_events", new=mock_get_task_events),
            patch.object(
                self.state.federation_manager, "can_access_run_space", return_value=True
            ),
            patch(
                f"{__name__}.get_current_account_info",
                return_value=AuthenticatedUser(user_id="user-123"),
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers"
                ".extensions.notify_result_delivered"
            ) as notify_result_delivered,
        ):
            msgs = list(
                control_handlers.stream_run_events(
                    request, get_current_account_info(), self.state, ctx.is_active
                )
            )

        # Assert
        notify_result_delivered.assert_called_once_with(
            mock_run, "user-123", RESULT_DELIVERY_CHANNEL_CHAT
        )
        mock_get_task_events.assert_called_once_with(
            run_ids=[run_id],
            task_ids=[123],
            after_task_event_id=4,
        )
        self.assertEqual([message.task_event.id for message in msgs], [6])
        self.assertTrue(
            all(isinstance(message, StreamRunEventsResponse) for message in msgs)
        )

    def test_streamrunevents_stops_when_client_is_inactive(self) -> None:
        """Test StreamRunEvents stops when the client disconnects."""
        run_id = 789
        request = StreamRunEventsRequest(run_id=run_id)
        ctx = self.make_context()
        mock_run = Mock(
            space_id=NOOP_FEDERATION_ID,
            primary_task_id=123,
            status=RunStatus(Status.RUNNING, "", ""),
        )

        with (
            patch.object(self.state, "get_run", return_value=[mock_run]),
            patch.object(
                self.state.federation_manager, "can_access_run_space", return_value=True
            ),
            patch(
                f"{__name__}.get_current_account_info",
                return_value=AuthenticatedUser(user_id="user-123"),
            ),
        ):
            msgs = list(
                control_handlers.stream_run_events(
                    request, get_current_account_info(), self.state, ctx.is_active
                )
            )

        self.assertEqual(msgs, [])
        ctx.is_active.assert_called_once_with()

    def test_stoprun_auth_unsuccessful_when_not_federation_member(self) -> None:
        """Test StopRun raises when requester is not a federation member."""
        run_id = self._create_dummy_run("run-owner")
        request = StopRunRequest(run_id=run_id)

        with (
            patch(
                f"{__name__}.get_current_account_info",
                return_value=AuthenticatedUser(user_id="user-123"),
            ),
            patch.object(
                self.state.federation_manager,
                "can_access_run_space",
                return_value=False,
            ),
        ):
            with self.assertRaises(FlowerError) as cm:
                control_handlers.stop_run(
                    request, get_current_account_info(), self.state
                )
            self.assertEqual(cm.exception.code, ApiErrorCode.FEDERATION_NOT_FOUND)

    def test_stoprun_auth_successful(self) -> None:
        """Test StopRun succeeds for a federation member."""
        run_id = self._create_dummy_run("run-owner")
        request = StopRunRequest(run_id=run_id)

        with (
            patch(
                f"{__name__}.get_current_account_info",
                return_value=AuthenticatedUser(user_id="user-123"),
            ),
            patch.object(
                self.state.federation_manager, "can_access_run_space", return_value=True
            ),
        ):
            response = control_handlers.stop_run(
                request, get_current_account_info(), self.state
            )
            self.assertTrue(response.success)
            runs = self.state.get_run(run_ids=[run_id])
            run = runs[0] if runs else None
            self.assertEqual(cast(Run, run).status.status, Status.FINISHED)
            self.assertEqual(cast(Run, run).status.sub_status, SubStatus.STOPPED)

    def test_listruns_auth_unsuccessful_when_not_federation_member(self) -> None:
        """Test ListRuns raises when requester is not a federation member."""
        run_id = self._create_dummy_run("run-owner")
        request = ListRunsRequest(run_id=run_id)

        with (
            patch(
                f"{__name__}.get_current_account_info",
                return_value=AuthenticatedUser(
                    user_id="user-123", handle="test-account"
                ),
            ),
            patch.object(
                self.state.federation_manager,
                "can_access_run_space",
                return_value=False,
            ),
        ):
            with self.assertRaises(FlowerError) as cm:
                control_handlers.list_runs(
                    request, get_current_account_info(), self.state
                )
            self.assertEqual(cm.exception.code, ApiErrorCode.FEDERATION_NOT_FOUND)

    def test_listruns_auth_run_success(self) -> None:
        """Test ListRuns succeeds for a federation member."""
        run_id = self._create_dummy_run("run-owner")
        request = ListRunsRequest(run_id=run_id)

        with (
            patch(
                f"{__name__}.get_current_account_info",
                return_value=AuthenticatedUser(
                    user_id="user-123", handle="test-account"
                ),
            ),
            patch.object(
                self.state.federation_manager, "can_access_run_space", return_value=True
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers.resolve_account_ids",
                return_value={"run-owner": "owner-account"},
            ),
        ):
            response = control_handlers.list_runs(
                request, get_current_account_info(), self.state
            )
            self.assertEqual(set(response.run_dict.keys()), {run_id})
            self.assertEqual(response.run_dict[run_id].account_name, "owner-account")


class TestValidateFederationAndNodesInRequest(unittest.TestCase):
    """Tests for federation and node validation helpers."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        objectstore_factory = Mock(store=Mock(return_value=Mock()))
        self.state_factory = LinkStateFactory(
            FLWR_IN_MEMORY_DB_NAME, NoOpFederationManager(), objectstore_factory
        )
        account_info = AuthenticatedUser(
            user_id=NOOP_FLWR_AID, handle=NOOP_ACCOUNT_NAME
        )
        self.aid: str = account_info.user_id
        shared_account_info.set(account_info)
        self.state = self.state_factory.state()

    def _create_owned_node(self, owner_aid: str) -> int:
        """Create a node owned by the given flwr_aid."""
        pub_key = public_key_to_bytes(generate_key_pairs()[1])
        return self.state.create_node(
            owner_aid=owner_aid,
            owner_name="test_owner",
            public_key=pub_key,
            heartbeat_interval=10,
        )

    # --- _validate_federation_membership_in_request tests ---

    def test_validate_membership_raises_when_federation_not_specified(self) -> None:
        """Test raises FlowerError when federation name is empty."""
        with self.assertRaises(FlowerError) as cm:
            _validate_federation_membership_in_request(self.state, self.aid, "")
        self.assertEqual(cm.exception.code, ApiErrorCode.FEDERATION_NOT_SPECIFIED)

    def test_validate_membership_raises_when_federation_not_found(self) -> None:
        """Test raises when federation does not exist."""
        with self.assertRaises(FlowerError) as cm:
            _validate_federation_membership_in_request(
                self.state, self.aid, "@me/missing"
            )
        self.assertEqual(cm.exception.code, ApiErrorCode.FEDERATION_NOT_FOUND)

    def test_validate_membership_raises_when_not_a_member(self) -> None:
        """Test raises when flwr_aid is not a member of the federation."""
        with self.assertRaises(FlowerError) as cm:
            _validate_federation_membership_in_request(
                self.state, "wrong-aid", NOOP_FEDERATION_ID
            )
        self.assertEqual(cm.exception.code, ApiErrorCode.FEDERATION_NOT_FOUND)

    # --- _validate_federation_and_node_in_request tests ---

    def test_validate_raises_when_federation_not_specified(self) -> None:
        """Test raises FlowerError when federation name is empty."""
        with self.assertRaises(FlowerError) as cm:
            _validate_federation_and_node_in_request(self.state, self.aid, "", 1)
        self.assertEqual(cm.exception.code, ApiErrorCode.FEDERATION_NOT_SPECIFIED)

    def test_validate_raises_when_node_not_owned(self) -> None:
        """Test raises when a node is not owned by the requester."""
        # Create a node owned by someone else
        node_id = self._create_owned_node("other-aid")
        with self.assertRaises(FlowerError) as cm:
            _validate_federation_and_node_in_request(
                self.state, self.aid, NOOP_FEDERATION_ID, node_id
            )
        self.assertEqual(cm.exception.code, ApiErrorCode.NODE_NOT_FOUND_OR_NOT_OWNER)

    def test_validate_raises_when_node_does_not_exist(self) -> None:
        """Test raises when a node ID does not exist."""
        with self.assertRaises(FlowerError) as cm:
            _validate_federation_and_node_in_request(
                self.state, self.aid, NOOP_FEDERATION_ID, 999999
            )
        self.assertEqual(cm.exception.code, ApiErrorCode.NODE_NOT_FOUND_OR_NOT_OWNER)

    # --- AddNodeToFederation / RemoveNodeFromFederation integration tests ---

    def test_add_node_to_federation_success(self) -> None:
        """Test AddNodeToFederation succeeds with valid inputs."""
        node_id = self._create_owned_node(self.aid)
        request = AddNodeToFederationRequest(
            federation_name=NOOP_FEDERATION_ID, node_id=node_id
        )
        with patch.object(
            self.state.federation_manager,
            "add_supernode",
            return_value=None,
        ) as mock_add:
            response = control_handlers.add_node_to_federation(
                request, get_current_account_info(), self.state
            )

        mock_add.assert_called_once_with(
            flwr_aid=self.aid,
            federation_id=NOOP_FEDERATION_ID,
            node_id=node_id,
        )
        self.assertIsInstance(response, AddNodeToFederationResponse)

    def test_add_node_to_federation_raises_no_federation(self) -> None:
        """Test AddNodeToFederation raises when no federation is specified."""
        request = AddNodeToFederationRequest(federation_name="", node_id=1)
        with self.assertRaises(FlowerError) as cm:
            control_handlers.add_node_to_federation(
                request, get_current_account_info(), self.state
            )
        self.assertEqual(cm.exception.code, ApiErrorCode.FEDERATION_NOT_SPECIFIED)

    def test_remove_node_from_federation_success(self) -> None:
        """Test RemoveNodeFromFederation succeeds with valid inputs."""
        node_id = self._create_owned_node(self.aid)
        request = RemoveNodeFromFederationRequest(
            federation_name=NOOP_FEDERATION_ID, node_id=node_id
        )
        with patch.object(
            self.state.federation_manager,
            "remove_supernode",
            return_value=None,
        ) as mock_remove:
            response = control_handlers.remove_node_from_federation(
                request, get_current_account_info(), self.state
            )

        mock_remove.assert_called_once_with(
            flwr_aid=self.aid,
            federation_id=NOOP_FEDERATION_ID,
            node_id=node_id,
        )
        self.assertIsInstance(response, RemoveNodeFromFederationResponse)

    def test_remove_node_from_federation_raises_no_federation(self) -> None:
        """Test RemoveNodeFromFederation raises when no federation is specified."""
        request = RemoveNodeFromFederationRequest(federation_name="", node_id=1)
        with self.assertRaises(FlowerError) as cm:
            control_handlers.remove_node_from_federation(
                request, get_current_account_info(), self.state
            )
        self.assertEqual(cm.exception.code, ApiErrorCode.FEDERATION_NOT_SPECIFIED)


@pytest.mark.parametrize(
    ("value", "expected"), [(None, 0.5), ("0.1", 0.1), ("0.01", 0.01), ("60", 60.0)]
)
def test_stream_run_events_poll_interval(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: float
) -> None:
    """Read the interval once per stream and use it for every polling sleep."""
    monkeypatch.delenv("FLWR_RUN_EVENTS_STREAM_INTERVAL", raising=False)
    if value is not None:
        monkeypatch.setenv("FLWR_RUN_EVENTS_STREAM_INTERVAL", value)
    run = Mock(primary_task_id=123, status=RunStatus(Status.RUNNING, "", ""))
    state = Mock()
    state.get_run.return_value = [run]
    state.get_task_events.return_value = []
    with patch(
        "flwr.superlink.servicer.control.control_handlers.time.sleep",
        side_effect=lambda _: monkeypatch.setenv(
            "FLWR_RUN_EVENTS_STREAM_INTERVAL", "invalid"
        ),
    ) as sleep:
        events = control_handlers.stream_run_events(
            StreamRunEventsRequest(run_id=789),
            Mock(),
            state,
            Mock(side_effect=[True, True, False]),
        )
        assert not list(events)

    assert sleep.call_args_list == [call(expected), call(expected)]


@pytest.mark.parametrize(
    "value", ["", "invalid", "0", "-1", "0.009", "60.1", "nan", "inf", "-inf"]
)
def test_stream_run_events_rejects_invalid_poll_interval(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """Reject invalid intervals before returning the event generator."""
    monkeypatch.setenv("FLWR_RUN_EVENTS_STREAM_INTERVAL", value)
    state = Mock()
    state.get_run.return_value = [Mock()]
    with pytest.raises(ValueError, match="FLWR_RUN_EVENTS_STREAM_INTERVAL"):
        control_handlers.stream_run_events(
            StreamRunEventsRequest(run_id=789), Mock(), state
        )
    state.get_task_events.assert_not_called()


def test_format_verification_compact() -> None:
    """One test covering both 'with entries' and 'None' input."""
    # Case 1: verifications list present
    verifications: list[dict[str, str]] = [
        {"public_key_id": "key1", "sig": "abc", "algo": "ed25519"},
        {"public_key_id": "key2", "sig": "def", "algo": "ed25519"},
    ]
    out: dict[str, str] = _format_verification(verifications)

    # Should mark valid
    assert out["valid_license"] == "Valid"
    # public_key_id -> JSON of remaining fields
    v1: dict[str, str] = json.loads(out["key1"])
    v2: dict[str, str] = json.loads(out["key2"])
    assert v1 == {"sig": "abc", "algo": "ed25519"}
    assert v2 == {"sig": "def", "algo": "ed25519"}
