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
"""Tests for Control API handler functions."""

# pylint: disable=too-many-lines

import hashlib
import unittest
from datetime import timedelta
from typing import Any, cast
from unittest.mock import Mock, call, patch
from uuid import UUID

import pytest

from flwr.common.constant import (
    ACCESS_TOKEN_KEY,
    INT64_MAX_VALUE,
    NOOP_ACCOUNT_NAME,
    NOOP_FLWR_AID,
    REFRESH_TOKEN_KEY,
)
from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    AddAppRequest,
    AddAppResponse,
    AgentConfig,
    AppInfo,
    ConnectorTool,
    ListAppAssociationsRequest,
    ListAppsRequest,
    ListAppsResponse,
    ListAutomationsRequest,
    ListConnectorToolsRequest,
    ListConnectorToolsResponse,
    ListRunSeriesEventsRequest,
    ListRunsRequest,
    RefreshAuthTokensRequest,
    RemoveAppRequest,
    RemoveAppResponse,
    StartAutomationRequest,
    StartRunRequest,
    StopAutomationRequest,
    StreamEventsRequest,
    StreamEventsResponse,
    UpdateRunSeriesDescriptionRequest,
)
from flwr.proto.federation_config_pb2 import SimulationConfig  # pylint: disable=E0611
from flwr.proto.runseries_pb2 import RunSeries  # pylint: disable=E0611
from flwr.proto.space_pb2 import SpaceParticipant  # pylint: disable=E0611
from flwr.proto.task_pb2 import TaskEvent  # pylint: disable=E0611
from flwr.server.superlink.linkstate import LinkState, LinkStateFactory
from flwr.supercore.auth.typing import AuthenticatedUser
from flwr.supercore.constant import (
    AGENT_MESSAGE_CONTENT_RECORD_KEY,
    AGENT_MESSAGE_TEXT_KEY,
    FLOWER_AGENT_APP_ID,
    FLWR_IN_MEMORY_DB_NAME,
    NOOP_FEDERATION_ID,
    AutomationStatus,
    SpaceItemType,
    TaskType,
)
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.fab import Fab
from flwr.supercore.task_process.connector import registry as connector_registry
from flwr.supercore.task_process.connector.definition import (
    ActionAccess,
    ActionDefinition,
)
from flwr.supercore.typing import ConnectorRecord
from flwr.superlink.auth_plugin import ControlAuthnPlugin
from flwr.superlink.extensions import RESULT_DELIVERY_CHANNEL_CHAT
from flwr.superlink.federation import NoOpFederationManager

from . import control_handlers
from .control_handlers import (
    add_app,
    list_app_associations,
    list_apps,
    list_automations,
    list_run_series_events,
    list_runs,
    process_pending_agent_runs,
    refresh_auth_tokens,
    remove_app,
    start_automation,
    start_run,
    stop_automation,
    stream_events,
    update_run_series_description,
)

_ACCOUNT = AuthenticatedUser(user_id="alice", handle="Alice")


def _connector_state(connector: ConnectorRecord | None) -> Mock:
    state = Mock(spec=LinkState)
    state.get_connector_by_id.return_value = connector
    state.federation_manager = Mock()
    state.federation_manager.exists.return_value = True
    state.federation_manager.has_member.return_value = True
    return state


def _connector_record(agent_id: UUID | None = None) -> ConnectorRecord:
    return ConnectorRecord(
        connector_id=7,
        federation_id=None if agent_id else "@alice/federation",
        connector_ref="slack",
        credentials_json='{"access_token":"secret"}',
        config_json='{"team":"example"}',
        agent_id=agent_id,
    )


class TestControlHandlers(unittest.TestCase):  # pylint: disable=R0904
    """Test Control API handlers."""

    def setUp(self) -> None:
        """Create an in-memory LinkState and account."""
        self.state: LinkState = LinkStateFactory(
            FLWR_IN_MEMORY_DB_NAME,
            NoOpFederationManager(),
            Mock(),
        ).state()
        self.account = AuthenticatedUser(
            user_id=NOOP_FLWR_AID,
            handle=NOOP_ACCOUNT_NAME,
        )

    def _create_dummy_run(self, federation_id: str = NOOP_FEDERATION_ID) -> int:
        """Create a run owned by the test account."""
        return self.state.create_run(
            "flwr/demo",
            "v0.0.1",
            "hash123",
            {},
            federation_id,
            None,
            self.account.user_id,
            TaskType.SERVER_APP,
        )

    def test_process_pending_agent_runs(self) -> None:
        """Resolve an AgentApp and create one Run for an unread user item."""
        agent = self.state.create_agent(
            self.account.user_id,
            "owner",
            AgentConfig(name="Agent", app_spec="@publisher/app"),
        )
        assert agent is not None
        space_id = self.state.get_spaces(self.account.user_id)[0].id
        item = self.state.store_space_item(
            space_id,
            SpaceItemType.MESSAGE,
            "User message",
            SpaceParticipant(flwr_aid=self.account.user_id),
        )
        assert item is not None
        config = {
            "project": {"name": "app", "version": "1.0"},
            "tool": {
                "flwr": {
                    "app": {
                        "publisher": "publisher",
                        "components": {"agentapp": "app:app"},
                    }
                }
            },
        }
        with (
            patch.object(
                control_handlers, "_get_remote_fab", return_value=(b"fab", {}, None)
            ) as resolve,
            patch.object(control_handlers, "get_fab_config", return_value=config),
        ):
            process_pending_agent_runs(self.state)
            process_pending_agent_runs(self.state)
        resolve.assert_called_once_with(agent.config.app_spec)
        runs = self.state.get_run()
        assert len(runs) == 1 and runs[0].agent_id == UUID(agent.id)
        assert runs[0].trigger_item_id == item.id

    def test_list_runs_defaults_to_twenty(self) -> None:
        """Apply default pagination to an empty page without a caller handle."""
        state = Mock(spec=LinkState)
        state.federation_manager = NoOpFederationManager()
        state.get_run.return_value = []

        account = AuthenticatedUser(user_id=self.account.user_id)
        response = list_runs(ListRunsRequest(), account, state)

        self.assertFalse(response.run_dict)

        state.get_run.assert_called_once_with(
            flwr_aids=[self.account.user_id],
            federation_ids=[NOOP_FEDERATION_ID, None],
            order_by="pending_at",
            ascending=False,
            limit=20,
            skip=0,
        )

    def test_list_runs_filters_membership_and_retains_owned_space_runs(self) -> None:
        """Filter federation access before paging while retaining owned Space runs."""
        federation_run_id = self._create_dummy_run()
        space_id = self.state.create_space(space_id="@alice/shared", participants=[]).id
        space_run_ids = [
            self.state.create_run(
                "flwr/demo",
                "v0.0.1",
                "hash123",
                {},
                None,
                None,
                flwr_aid,
                TaskType.AGENT_APP,
                space_id=space_id,
                user_prompt="Hello",
            )
            for flwr_aid in [self.account.user_id, "other-account"]
        ]
        owned_space_run_id = space_run_ids[0]
        self._create_dummy_run("@owner/inaccessible")

        # Scope selection and caller ownership apply before ordering and pagination.
        response = list_runs(ListRunsRequest(), self.account, self.state)
        assert set(response.run_dict) == {federation_run_id, owned_space_run_id}
        response = list_runs(ListRunsRequest(limit=1), self.account, self.state)
        assert set(response.run_dict) == {owned_space_run_id}
        response = list_runs(ListRunsRequest(limit=1, skip=1), self.account, self.state)
        assert set(response.run_dict) == {federation_run_id}
        with patch.object(
            self.state.federation_manager, "get_federations", return_value=[]
        ):
            response = list_runs(ListRunsRequest(), self.account, self.state)
        assert set(response.run_dict) == {owned_space_run_id}

    def _create_dummy_run_series(
        self, series_id: int, run_ids: list[int] | None = None
    ) -> None:
        """Create a run series in the in-memory state."""
        cast(Any, self.state).run_series_store[series_id] = RunSeries(
            series_id=series_id,
            federation=NOOP_FEDERATION_ID,
            description=f"series {series_id}",
            created_at="2026-05-29T00:00:00+00:00",
            updated_at="2026-05-30T00:00:00+00:00",
            run_ids=run_ids or [],
        )

    def test_list_run_series_events_returns_only_primary_task_events(self) -> None:
        """Return primary-task events from every run in the series."""
        run_ids = [self._create_dummy_run() for _ in range(2)]
        primary_task_ids = [
            cast(int, self.state.get_run(run_ids=[run_id])[0].primary_task_id)
            for run_id in run_ids
        ]
        child_task_id = self.state.create_task(
            task_type=TaskType.CONNECTOR, run_id=run_ids[0], space_id=None
        )
        assert child_task_id is not None
        self._create_dummy_run_series(10, run_ids)
        self.assertTrue(
            self.state.store_task_events(
                [
                    TaskEvent(
                        run_id=run_ids[0],
                        task_id=primary_task_ids[0],
                        event="response.created",
                        data='{"type":"response.created"}',
                    ),
                    TaskEvent(
                        run_id=run_ids[0],
                        task_id=child_task_id,
                        event="response.output_text.delta",
                        data='{"type":"response.output_text.delta","delta":"child"}',
                    ),
                    TaskEvent(
                        run_id=run_ids[1],
                        task_id=primary_task_ids[1],
                        event="response.completed",
                        data='{"type":"response.completed"}',
                    ),
                ]
            )
        )

        with patch(
            "flwr.superlink.servicer.control.control_handlers"
            ".extensions.notify_result_delivered"
        ) as notify_result_delivered:
            response = list_run_series_events(
                ListRunSeriesEventsRequest(series_id=10), self.account, self.state
            )

        self.assertEqual([event.task_id for event in response.events], primary_task_ids)
        runs = self.state.get_run(run_ids=run_ids)
        notify_result_delivered.assert_has_calls(
            [
                call(run, self.account.user_id, RESULT_DELIVERY_CHANNEL_CHAT)
                for run in runs
            ],
            any_order=True,
        )
        self.assertEqual(notify_result_delivered.call_count, len(runs))

    def test_list_run_series_events_hides_unauthorized_series(self) -> None:
        """Reject event history access outside the caller's federations."""
        self._create_dummy_run_series(10)

        with (
            patch.object(
                self.state.federation_manager, "has_member", return_value=False
            ),
            self.assertRaises(FlowerError) as error,
        ):
            list_run_series_events(
                ListRunSeriesEventsRequest(series_id=10), self.account, self.state
            )

        self.assertEqual(error.exception.code, ApiErrorCode.RUN_SERIES_ID_NOT_FOUND)

    def test_update_run_series_description_returns_updated_series(self) -> None:
        """Normalize and persist a description at the maximum length."""
        self._create_dummy_run_series(10)
        description = "a" * 80

        with patch.object(
            self.state,
            "set_run_series_description",
            wraps=self.state.set_run_series_description,
        ) as set_description:
            response = update_run_series_description(
                UpdateRunSeriesDescriptionRequest(
                    series_id=10, description=f"  {description}  "
                ),
                self.account,
                self.state,
            )

        set_description.assert_called_once_with(10, description)
        self.assertEqual(response.series.series_id, 10)
        self.assertEqual(response.series.description, description)

    def test_update_run_series_description_rejects_invalid_description(self) -> None:
        """Reject blank descriptions and descriptions longer than 80 characters."""
        self._create_dummy_run_series(10)

        for description in ("  ", "a" * 81):
            with (
                self.subTest(description=description),
                self.assertRaises(FlowerError) as error,
            ):
                update_run_series_description(
                    UpdateRunSeriesDescriptionRequest(
                        series_id=10, description=description
                    ),
                    self.account,
                    self.state,
                )

            self.assertEqual(
                error.exception.code,
                ApiErrorCode.INVALID_RUN_SERIES_DESCRIPTION,
            )

    def test_update_run_series_description_hides_missing_and_unauthorized(self) -> None:
        """Return the same not-found error for missing and inaccessible series."""
        self._create_dummy_run_series(10)

        for series_id, is_member in ((11, True), (10, False)):
            with (
                self.subTest(series_id=series_id, is_member=is_member),
                patch.object(
                    self.state.federation_manager,
                    "has_member",
                    return_value=is_member,
                ),
                self.assertRaises(FlowerError) as error,
            ):
                update_run_series_description(
                    UpdateRunSeriesDescriptionRequest(
                        series_id=series_id, description="Title"
                    ),
                    self.account,
                    self.state,
                )

            self.assertEqual(error.exception.code, ApiErrorCode.RUN_SERIES_ID_NOT_FOUND)

    def test_refresh_auth_tokens_returns_rotated_tokens(self) -> None:
        """Return both tokens produced by the authentication plugin."""
        authn_plugin = Mock(spec=ControlAuthnPlugin)
        authn_plugin.refresh_tokens.return_value = (
            [
                (ACCESS_TOKEN_KEY, "new-access-token"),
                (REFRESH_TOKEN_KEY, "new-refresh-token"),
            ],
            self.account,
        )

        response = refresh_auth_tokens(
            RefreshAuthTokensRequest(refresh_token="old-refresh-token"),
            authn_plugin,
        )

        self.assertEqual(response.access_token, "new-access-token")
        self.assertEqual(response.refresh_token, "new-refresh-token")
        authn_plugin.refresh_tokens.assert_called_once_with(
            [(REFRESH_TOKEN_KEY, "old-refresh-token")]
        )

    def test_refresh_auth_tokens_rejects_missing_token(self) -> None:
        """Reject an empty refresh token before invoking the plugin."""
        authn_plugin = Mock(spec=ControlAuthnPlugin)

        with self.assertRaises(FlowerError) as exc_context:
            refresh_auth_tokens(RefreshAuthTokensRequest(), authn_plugin)

        self.assertEqual(
            exc_context.exception.code,
            ApiErrorCode.ACCOUNT_AUTHENTICATION_FAILED,
        )
        authn_plugin.refresh_tokens.assert_not_called()

    def test_refresh_auth_tokens_rejects_invalid_plugin_results(self) -> None:
        """Reject incomplete or malformed tokens and missing account information."""
        valid_tokens: list[tuple[str, str | bytes]] = [
            (ACCESS_TOKEN_KEY, "new-access-token"),
            (REFRESH_TOKEN_KEY, "new-refresh-token"),
        ]
        invalid_results: list[
            tuple[list[tuple[str, str | bytes]] | None, AuthenticatedUser | None]
        ] = [
            (None, None),
            (valid_tokens, None),
            ([(ACCESS_TOKEN_KEY, "new-access-token")], self.account),
            (
                [
                    (ACCESS_TOKEN_KEY, "first-access-token"),
                    (ACCESS_TOKEN_KEY, "second-access-token"),
                    (REFRESH_TOKEN_KEY, "new-refresh-token"),
                ],
                self.account,
            ),
            (
                [
                    (ACCESS_TOKEN_KEY, b"new-access-token"),
                    (REFRESH_TOKEN_KEY, "new-refresh-token"),
                ],
                self.account,
            ),
        ]

        for tokens, account in invalid_results:
            with self.subTest(tokens=tokens, account=account):
                authn_plugin = Mock(spec=ControlAuthnPlugin)
                authn_plugin.refresh_tokens.return_value = (tokens, account)

                with self.assertRaises(FlowerError) as exc_context:
                    refresh_auth_tokens(
                        RefreshAuthTokensRequest(refresh_token="secret-refresh-token"),
                        authn_plugin,
                    )

                self.assertEqual(
                    exc_context.exception.code,
                    ApiErrorCode.ACCOUNT_AUTHENTICATION_FAILED,
                )
                self.assertNotIn("secret-refresh-token", str(exc_context.exception))

    def test_refresh_auth_tokens_requires_authentication_plugin(self) -> None:
        """Return the established error when authentication is unavailable."""
        with self.assertRaises(FlowerError) as exc_context:
            refresh_auth_tokens(RefreshAuthTokensRequest(refresh_token="token"), None)

        self.assertEqual(exc_context.exception.code, ApiErrorCode.NO_ACCOUNT_AUTH)

    def test_start_run_requires_resolved_handle_before_creating_state(self) -> None:
        """A provider username cannot substitute for a local account namespace."""
        state = Mock(spec=LinkState)
        user = AuthenticatedUser(user_id="aid", provider_username="provider-name")

        with self.assertRaises(FlowerError) as error:
            start_run(StartRunRequest(), user, state)

        self.assertEqual(
            error.exception.code, ApiErrorCode.ACCOUNT_AUTHENTICATION_FAILED
        )
        state.create_run.assert_not_called()

    def test_start_run_reuses_fab_by_hash(self) -> None:
        """Test StartRun reuses a stored FAB by hash."""
        fab_content = b"stored FAB"
        fab_hash = hashlib.sha256(fab_content).hexdigest()
        self.state.store_app(
            fab=Fab(fab_hash, fab_content, {}),
            federation_id=NOOP_FEDERATION_ID,
            app_id="@flwr/demo",
            app_type=TaskType.SERVER_APP,
            added_by=self.account.user_id,
        )

        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config",
                return_value={"tool": {"flwr": {"app": {}}}},
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers"
                ".get_metadata_from_config",
                return_value=("flwr/demo", "v0.0.1"),
            ),
            patch.object(self.state, "store_app") as mock_store_app,
        ):
            request = StartRunRequest(federation=NOOP_FEDERATION_ID)
            request.app_spec = "@flwr/demo==0.0.1"
            request.fab.hash_str = fab_hash
            response = start_run(request, self.account, self.state)

        mock_store_app.assert_not_called()
        run = self.state.get_run(run_ids=[response.run_id])[0]
        self.assertEqual(run.fab_hash, fab_hash)
        self.assertEqual(run.primary_task_type, TaskType.SERVER_APP)
        tasks = self.state.get_tasks()
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].type, TaskType.SERVER_APP)
        apps = self.state.list_apps(NOOP_FEDERATION_ID)
        self.assertEqual(
            [(app.app_id, app.fab_hash, app.app_type) for app in apps],
            [("@flwr/demo", fab_hash, TaskType.SERVER_APP)],
        )

    def test_start_run_uses_and_refreshes_stale_hub_fab(self) -> None:
        """Start from the cached FAB and refresh it in the background."""
        fab_hash = self.state.store_app(
            Fab("", b"cached FAB", {}),
            NOOP_FEDERATION_ID,
            "@flwr/demo",
            TaskType.SERVER_APP,
            self.account.user_id,
            is_hub_app=True,
        )
        request = StartRunRequest(app_spec="@flwr/demo", federation=NOOP_FEDERATION_ID)
        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config",
                return_value={"tool": {"flwr": {"app": {}}}},
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers"
                ".get_metadata_from_config",
                return_value=("flwr/demo", "1.0.0"),
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers"
                ".HUB_APP_REFRESH_INTERVAL",
                timedelta(seconds=-1),
            ),
            patch("flwr.superlink.servicer.control.control_handlers.Thread") as thread,
            patch(
                "flwr.superlink.servicer.control.control_handlers._get_remote_fab"
            ) as get_remote_fab,
        ):
            response = start_run(request, self.account, self.state)

        get_remote_fab.assert_not_called()
        thread.return_value.start.assert_called_once()
        run = self.state.get_run(run_ids=[response.run_id])[0]
        self.assertEqual(run.fab_hash, fab_hash)

    def test_start_run_persists_user_prompt_instruction(self) -> None:
        """Persist the user prompt as an AgentApp instruction."""
        request = StartRunRequest(federation=NOOP_FEDERATION_ID)
        request.fab.content = b"AgentApp FAB"
        request.user_prompt = "Hello"

        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config",
                return_value={
                    "project": {"description": "Local agent"},
                    "tool": {
                        "flwr": {
                            "app": {
                                "config": {"agent": {"input": ""}},
                                "components": {"agentapp": "agent:app"},
                                "display-name": "Local Agent",
                                "color": "rose",
                            }
                        }
                    },
                },
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers"
                ".get_metadata_from_config",
                return_value=("flwr/agent", "v0.0.1"),
            ),
            patch.object(
                self.state.federation_manager,
                "get_simulation_config",
                return_value=SimulationConfig(),
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers"
                ".start_title_generation"
            ) as start_title,
        ):
            response = start_run(request, self.account, self.state)

        run = self.state.get_run(run_ids=[response.run_id])[0]
        app = self.state.list_apps(NOOP_FEDERATION_ID)[0]
        series = self.state.get_run_series(series_ids=[run.series_id])[0]
        tasks = self.state.get_tasks()
        self.assertEqual(run.primary_task_type, TaskType.AGENT_APP)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].type, TaskType.AGENT_APP)
        self.assertEqual(series.description, "Hello")
        self.assertEqual(app.app_type, TaskType.AGENT_APP)
        self.assertEqual(app.display_name, "Local Agent")
        self.assertEqual(app.description, "Local agent")
        self.assertEqual(app.color, "rose")
        self.assertEqual(self.state.get_task_events(run_ids=[response.run_id]), [])
        start_title.assert_called_once_with(
            self.state,
            run.series_id,
            "Hello",
        )
        messages = self.state.get_messages(
            dst_node_id=self.state.get_node_id(), run_id=response.run_id
        )
        agent_record = messages[0].content[AGENT_MESSAGE_CONTENT_RECORD_KEY]
        prompt = agent_record[AGENT_MESSAGE_TEXT_KEY]
        self.assertEqual(len(messages), 1)
        self.assertEqual(prompt, "Hello")

    def test_start_run_requires_user_prompt_for_agentapp(self) -> None:
        """Reject an AgentApp run without a user prompt."""
        for user_prompt in ("", " \n\t "):
            request = StartRunRequest(
                federation=NOOP_FEDERATION_ID, user_prompt=user_prompt
            )
            request.fab.content = b"AgentApp FAB"

            with (
                patch(
                    "flwr.superlink.servicer.control.control_handlers.get_fab_config",
                    return_value={"tool": {"flwr": {"app": {"config": {}}}}},
                ),
                patch(
                    "flwr.superlink.servicer.control.control_handlers._get_app_type",
                    return_value=TaskType.AGENT_APP,
                ),
                self.assertRaises(FlowerError) as error,
            ):
                start_run(request, self.account, self.state)

            self.assertEqual(
                error.exception.code,
                ApiErrorCode.AGENTAPP_USER_PROMPT_REQUIRED,
            )
        self.assertEqual(self.state.get_run(), [])

    def test_start_run_notifies_extension_after_persisting_run(self) -> None:
        """Notify the optional extension with the persisted run snapshot."""
        fab_content = b"stored FAB"
        fab_hash = hashlib.sha256(fab_content).hexdigest()
        self.state.store_app(
            fab=Fab(fab_hash, fab_content, {}),
            federation_id=NOOP_FEDERATION_ID,
            app_id="@flwr/demo",
            app_type=TaskType.SERVER_APP,
            added_by=self.account.user_id,
        )

        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config",
                return_value={"tool": {"flwr": {"app": {}}}},
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers"
                ".get_metadata_from_config",
                return_value=("flwr/demo", "v0.0.1"),
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers"
                ".extensions.notify_run_started"
            ) as notify_run_started,
        ):
            request = StartRunRequest(federation=NOOP_FEDERATION_ID)
            request.app_spec = "@flwr/demo==0.0.1"
            request.fab.hash_str = fab_hash
            response = start_run(
                request,
                self.account,
                self.state,
                source="web_ui",
            )

        run = self.state.get_run(run_ids=[response.run_id])[0]
        notify_run_started.assert_called_once()
        notified_run, source = notify_run_started.call_args.args
        self.assertEqual(notified_run.run_id, run.run_id)
        self.assertEqual(source, "web_ui")

    def test_start_run_rejects_unknown_fab_hash(self) -> None:
        """Test StartRun rejects an unknown FAB hash without an app spec."""
        request = StartRunRequest(federation=NOOP_FEDERATION_ID)
        request.fab.hash_str = "unknown"

        with self.assertRaises(FlowerError) as error:
            start_run(request, self.account, self.state)

        self.assertEqual(error.exception.code, ApiErrorCode.FAB_DOWNLOAD_FAILURE)

    def test_start_run_does_not_fetch_unknown_stored_app_from_hub(self) -> None:
        """StartRun rejects an unknown stored app without fetching from Hub."""
        request = StartRunRequest(
            app_spec="@flwr/demo",
            federation=NOOP_FEDERATION_ID,
        )
        request.fab.hash_str = "stale-hash"

        with patch(
            "flwr.superlink.servicer.control.control_handlers._get_remote_fab"
        ) as mock_get_remote_fab:
            with self.assertRaises(FlowerError) as error:
                start_run(request, self.account, self.state)

        self.assertEqual(error.exception.code, ApiErrorCode.FAB_DOWNLOAD_FAILURE)
        mock_get_remote_fab.assert_not_called()

    def test_list_apps(self) -> None:
        """List apps associated with the requested federation."""
        fab_hash = self.state.store_app(
            fab=Fab("", b"fab", {}),
            federation_id=NOOP_FEDERATION_ID,
            app_id="@flwr/demo",
            app_type=TaskType.SERVER_APP,
            added_by=self.account.user_id,
        )

        response = list_apps(
            ListAppsRequest(federation_id=NOOP_FEDERATION_ID),
            self.account,
            self.state,
        )

        self.assertEqual(
            [(app.app_id, app.fab_hash, app.app_type) for app in response.apps],
            [
                ("@flwr/demo", fab_hash, TaskType.SERVER_APP),
                (FLOWER_AGENT_APP_ID, "", TaskType.AGENT_APP),
            ],
        )
        flower_agent = response.apps[1]
        self.assertEqual(flower_agent.display_name, "Flower Agent")
        self.assertEqual(flower_agent.description, "Chat with Flower Agent")
        self.assertEqual(flower_agent.color, "yellow")

    def test_list_app_associations_only_returns_accessible_federations(self) -> None:
        """Exclude non-member and archived federations from app associations."""
        for federation_id in (
            NOOP_FEDERATION_ID,
            "@me/archived",
            "@other/private",
        ):
            self.state.store_app(
                fab=Fab("", federation_id.encode(), {}),
                federation_id=federation_id,
                app_id="@flwr/demo",
                app_type=TaskType.SERVER_APP,
                added_by=self.account.user_id,
            )

        with (
            patch.object(
                self.state.federation_manager,
                "get_federations",
                return_value=[
                    Mock(id=NOOP_FEDERATION_ID, archived=False),
                    Mock(id="@me/archived", archived=True),
                ],
            ),
            patch.object(
                self.state,
                "list_app_associations",
                wraps=self.state.list_app_associations,
            ) as state_list_app_associations,
        ):
            response = list_app_associations(
                ListAppAssociationsRequest(app_id="@flwr/demo"),
                self.account,
                self.state,
            )

        self.assertEqual(list(response.federation_ids), [NOOP_FEDERATION_ID])
        state_list_app_associations.assert_called_once_with(
            "@flwr/demo", [NOOP_FEDERATION_ID]
        )

    def test_list_app_associations_includes_default_flower_agent(self) -> None:
        """List active member federations for the default Flower Agent."""
        with patch.object(
            self.state.federation_manager,
            "get_federations",
            return_value=[
                Mock(id=NOOP_FEDERATION_ID, archived=False),
                Mock(id="@me/archived", archived=True),
            ],
        ):
            response = list_app_associations(
                ListAppAssociationsRequest(app_id=FLOWER_AGENT_APP_ID),
                self.account,
                self.state,
            )

        self.assertEqual(list(response.federation_ids), [NOOP_FEDERATION_ID])

    def test_list_apps_does_not_duplicate_stored_flower_agent(self) -> None:
        """List apps uses the stored Flower Agent entry when available."""
        fab_hash = self.state.store_app(
            fab=Fab("", b"fab", {}),
            federation_id=NOOP_FEDERATION_ID,
            app_id=FLOWER_AGENT_APP_ID,
            app_type=TaskType.AGENT_APP,
            added_by=self.account.user_id,
        )

        response = list_apps(
            ListAppsRequest(federation_id=NOOP_FEDERATION_ID),
            self.account,
            self.state,
        )

        self.assertEqual(
            [(app.app_id, app.fab_hash, app.app_type) for app in response.apps],
            [(FLOWER_AGENT_APP_ID, fab_hash, TaskType.AGENT_APP)],
        )

    def test_list_apps_preserves_hub_flag_over_wire(self) -> None:
        """ListApps preserves Hub provenance through protobuf serialization."""
        fab_hash = self.state.store_app(
            fab=Fab("", b"hub fab", {}),
            federation_id=NOOP_FEDERATION_ID,
            app_id="@flwr/demo",
            app_type=TaskType.AGENT_APP,
            added_by=self.account.user_id,
            is_hub_app=True,
        )

        response = list_apps(
            ListAppsRequest(federation_id=NOOP_FEDERATION_ID),
            self.account,
            self.state,
        )
        round_tripped = ListAppsResponse.FromString(response.SerializeToString())

        self.assertEqual(round_tripped.apps[0].fab_hash, fab_hash)
        self.assertTrue(round_tripped.apps[0].is_hub_app)

    def test_list_apps_preserves_unknown_hub_origin_over_wire(self) -> None:
        """ListApps leaves unknown legacy provenance absent over the wire."""
        app = AppInfo(
            app_id="@flwr/demo",
            fab_hash="legacy-hash",
            app_type=TaskType.AGENT_APP,
        )
        with patch.object(self.state, "list_apps", return_value=[app]):
            response = list_apps(
                ListAppsRequest(federation_id=NOOP_FEDERATION_ID),
                self.account,
                self.state,
            )

        round_tripped = ListAppsResponse.FromString(response.SerializeToString())

        self.assertFalse(round_tripped.apps[0].HasField("is_hub_app"))

    def test_add_and_remove_hub_app_metadata(self) -> None:
        """AddApp stores Hub metadata and the downloaded FAB."""
        fab_content = b"hub FAB"
        verification_dict = {"publisher-key": "verified"}
        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers._get_remote_fab",
                return_value=(fab_content, verification_dict, None),
            ) as mock_get_remote_fab,
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config",
                return_value={
                    "project": {"description": "Demo agent"},
                    "tool": {
                        "flwr": {
                            "app": {
                                "components": {"agentapp": "module:app"},
                                "display-name": "Demo Agent",
                                "color": "sky",
                            }
                        }
                    },
                },
            ),
        ):
            response = add_app(
                AddAppRequest(
                    federation_id=NOOP_FEDERATION_ID,
                    app_id="@flwr/demo",
                ),
                self.account,
                self.state,
            )

        self.assertEqual(response, AddAppResponse())
        mock_get_remote_fab.assert_called_once_with("@flwr/demo")
        fab_hash = hashlib.sha256(fab_content).hexdigest()
        apps = self.state.list_apps(NOOP_FEDERATION_ID)
        self.assertEqual(
            [(app.app_id, app.fab_hash, app.app_type) for app in apps],
            [("@flwr/demo", fab_hash, TaskType.AGENT_APP)],
        )
        self.assertTrue(apps[0].is_hub_app)
        self.assertEqual(apps[0].display_name, "Demo Agent")
        self.assertEqual(apps[0].description, "Demo agent")
        self.assertEqual(apps[0].color, "sky")
        self.assertEqual(
            self.state.get_app(NOOP_FEDERATION_ID, "@flwr/demo", fab_hash),
            Fab(fab_hash, fab_content, verification_dict),
        )

        remove_response = remove_app(
            RemoveAppRequest(
                federation_id=NOOP_FEDERATION_ID,
                app_id="@flwr/demo",
            ),
            self.account,
            self.state,
        )

        self.assertEqual(remove_response, RemoveAppResponse())
        self.assertEqual(self.state.list_apps(NOOP_FEDERATION_ID), [])

    def test_start_automation_preserves_recurrence_and_normalizes_start_at(
        self,
    ) -> None:
        """Normalize the start time and preserve a recurring interval."""
        # Prepare
        request = StartAutomationRequest(
            title="  Daily summary  ",
            start_at="2026-07-10T04:00:00-05:00",
            fixed_interval=60,
            max_runs=3,
            start_run_request=StartRunRequest(
                federation=NOOP_FEDERATION_ID,
                series_id=1,
            ),
        )

        # Execute
        response = start_automation(request, self.account, self.state)

        # Assert
        automation = self.state.list_automations(
            automation_ids=[response.automation_id],
            order_by="updated_at",
        )[0]
        self.assertEqual(automation.title, "Daily summary")
        self.assertEqual(
            (
                automation.series_id,
                automation.next_run_at,
                automation.fixed_interval,
                automation.remaining_runs,
            ),
            (response.series_id, "2026-07-10T09:00:00+00:00", 60, 3),
        )

    def test_start_automation_rejects_empty_title(self) -> None:
        """Reject empty and whitespace-only titles without storing an automation."""
        for title in ("", " \t\n "):
            with self.subTest(title=title):
                request = StartAutomationRequest(
                    title=title,
                    start_run_request=StartRunRequest(
                        federation=NOOP_FEDERATION_ID,
                        series_id=1,
                    ),
                )
                with self.assertRaises(FlowerError) as error:
                    start_automation(request, self.account, self.state)

                self.assertEqual(
                    error.exception.code, ApiErrorCode.INVALID_AUTOMATION_REQUEST
                )
                self.assertEqual(
                    error.exception.public_details,
                    "The automation title must be nonempty.",
                )

        self.assertEqual(self.state.list_automations(order_by="updated_at"), [])

    def test_start_automation_omits_interval_for_one_run(self) -> None:
        """Store and list one-run automations without a recurrence interval."""
        # Prepare
        request = StartAutomationRequest(
            title="Daily summary",
            fixed_interval=60,
            max_runs=1,
            start_run_request=StartRunRequest(
                federation=NOOP_FEDERATION_ID,
                series_id=1,
            ),
        )

        # Execute
        response = start_automation(request, self.account, self.state)
        stored_automation = self.state.list_automations(
            automation_ids=[response.automation_id],
            order_by="updated_at",
        )[0]
        listed_automation = list_automations(
            ListAutomationsRequest(federation=NOOP_FEDERATION_ID),
            self.account,
            self.state,
        ).automations[0]

        # Assert
        self.assertFalse(stored_automation.HasField("fixed_interval"))
        self.assertFalse(listed_automation.HasField("fixed_interval"))
        self.assertEqual(listed_automation.title, "Daily summary")

    def test_start_automation_stores_hub_app_without_fab(self) -> None:
        """Store Hub automations by app ID so dispatch fetches the latest FAB."""
        fab_content = b"current Hub FAB"
        self.state.store_app(
            fab=Fab("", fab_content, {}),
            federation_id=NOOP_FEDERATION_ID,
            app_id="@flwr/agent",
            app_type=TaskType.AGENT_APP,
            added_by=self.account.user_id,
            is_hub_app=True,
        )
        request = StartAutomationRequest(
            title="Daily summary",
            start_run_request=StartRunRequest(
                federation=NOOP_FEDERATION_ID,
                series_id=1,
            ),
        )
        request.start_run_request.fab.hash_str = hashlib.sha256(fab_content).hexdigest()
        request.start_run_request.fab.content = fab_content

        with (
            patch(
                "flwr.superlink.servicer.control.control_handlers.get_fab_config",
                return_value={"tool": {"flwr": {"app": {}}}},
            ),
            patch(
                "flwr.superlink.servicer.control.control_handlers"
                ".get_metadata_from_config",
                return_value=("flwr/agent", "1.0.0"),
            ),
        ):
            response = start_automation(request, self.account, self.state)

        claimed = self.state.claim_automation(
            response.automation_id,
            previous_next_run_at=response.next_run_at,
            next_run_at=None,
        )
        self.assertIsNotNone(claimed)
        stored_request, _ = cast(tuple[StartRunRequest, str], claimed)
        self.assertEqual(stored_request.app_spec, "@flwr/agent")
        self.assertFalse(stored_request.HasField("fab"))

    def test_start_automation_rejects_start_at_without_timezone(self) -> None:
        """Reject a start time without timezone information."""
        # Prepare
        request = StartAutomationRequest(
            title="Daily summary",
            start_at="2026-07-10T09:00:00",
            start_run_request=StartRunRequest(series_id=1),
        )

        # Execute
        with self.assertRaises(FlowerError) as error:
            start_automation(request, self.account, self.state)

        # Assert
        self.assertEqual(error.exception.code, ApiErrorCode.INVALID_AUTOMATION_REQUEST)
        self.assertEqual(
            error.exception.public_details,
            "The automation start_at value must be a valid ISO 8601 "
            "timestamp with a timezone.",
        )

    def test_list_automations(self) -> None:
        """List automations for a federation."""
        # Prepare
        automation = self.state.store_automation(
            federation_id=NOOP_FEDERATION_ID,
            flwr_aid=self.account.user_id,
            start_run_request=StartRunRequest(series_id=1),
            series_id=1,
            next_run_at="2026-07-10T09:00:00+00:00",
            max_runs=1,
            title="Daily summary",
        )

        # Execute
        response = list_automations(
            ListAutomationsRequest(federation=NOOP_FEDERATION_ID),
            self.account,
            self.state,
        )

        # Assert
        self.assertEqual(
            [item.automation_id for item in response.automations],
            [automation.automation_id],
        )

    def test_list_agent_automations(self) -> None:
        """List owned agent automations without changing legacy list results."""
        agent = self.state.create_agent(
            self.account.user_id,
            "owner",
            AgentConfig(name="Agent", app_spec="@publisher/app"),
        )
        other_agent = self.state.create_agent(
            "other", "other", AgentConfig(name="Other", app_spec="@publisher/app")
        )
        assert agent is not None and other_agent is not None
        agent_automation = self.state.store_automation(
            flwr_aid=self.account.user_id,
            agent_id=UUID(agent.id),
            start_run_request=StartRunRequest(user_prompt="Do work"),
            next_run_at="2026-07-10T09:00:00+00:00",
            max_runs=1,
            title="Daily summary",
        )
        legacy_automation = self.state.store_automation(
            federation_id=NOOP_FEDERATION_ID,
            flwr_aid=self.account.user_id,
            start_run_request=StartRunRequest(series_id=1),
            series_id=1,
            next_run_at="2026-07-10T09:00:00+00:00",
            max_runs=1,
            title="Daily summary",
        )

        request = ListAutomationsRequest(agent_id=agent.id)
        parsed = ListAutomationsRequest.FromString(request.SerializeToString())
        self.assertTrue(parsed.HasField("agent_id"))
        response = list_automations(request, self.account, self.state)
        self.assertEqual(
            [item.automation_id for item in response.automations],
            [agent_automation.automation_id],
        )
        legacy_response = list_automations(
            ListAutomationsRequest(), self.account, self.state
        )
        self.assertEqual(
            [item.automation_id for item in legacy_response.automations],
            [legacy_automation.automation_id],
        )
        with self.assertRaises(FlowerError) as error:
            list_automations(
                ListAutomationsRequest(agent_id=other_agent.id),
                self.account,
                self.state,
            )
        self.assertEqual(error.exception.code, ApiErrorCode.AGENT_NOT_FOUND)
        with self.assertRaises(FlowerError) as error:
            list_automations(
                ListAutomationsRequest(
                    federation=NOOP_FEDERATION_ID, agent_id=agent.id
                ),
                self.account,
                self.state,
            )
        self.assertEqual(error.exception.code, ApiErrorCode.INVALID_AUTOMATION_REQUEST)

    def test_stop_automation(self) -> None:
        """Stop an active automation."""
        # Prepare
        automation = self.state.store_automation(
            federation_id=NOOP_FEDERATION_ID,
            flwr_aid=self.account.user_id,
            start_run_request=StartRunRequest(series_id=1),
            series_id=1,
            next_run_at="2026-07-10T09:00:00+00:00",
            max_runs=1,
            title="Daily summary",
        )

        # Execute
        stop_automation(
            StopAutomationRequest(automation_id=automation.automation_id),
            self.account,
            self.state,
        )

        # Assert
        stopped = self.state.list_automations(
            automation_ids=[automation.automation_id],
            statuses=[AutomationStatus.STOPPED],
            order_by="updated_at",
        )
        self.assertEqual(
            [item.automation_id for item in stopped],
            [automation.automation_id],
        )

    def test_stop_agent_automation_checks_owner(self) -> None:
        """Allow the owner to stop an agent automation and reject other accounts."""
        agent = self.state.create_agent(
            self.account.user_id,
            "owner",
            AgentConfig(name="Agent", app_spec="@publisher/app"),
        )
        other_agent = self.state.create_agent(
            "other", "other", AgentConfig(name="Other", app_spec="@publisher/app")
        )
        assert agent is not None and other_agent is not None
        owned = self.state.store_automation(
            flwr_aid=self.account.user_id,
            agent_id=UUID(agent.id),
            start_run_request=StartRunRequest(user_prompt="Do work"),
            next_run_at="2026-07-10T09:00:00+00:00",
            max_runs=1,
            title="Daily summary",
        )
        foreign = self.state.store_automation(
            flwr_aid="other",
            agent_id=UUID(other_agent.id),
            start_run_request=StartRunRequest(user_prompt="Private"),
            next_run_at="2026-07-10T09:00:00+00:00",
            max_runs=1,
            title="Daily summary",
        )

        stop_automation(
            StopAutomationRequest(automation_id=owned.automation_id),
            self.account,
            self.state,
        )
        with self.assertRaises(FlowerError) as error:
            stop_automation(
                StopAutomationRequest(automation_id=foreign.automation_id),
                self.account,
                self.state,
            )
        self.assertEqual(error.exception.code, ApiErrorCode.AGENT_NOT_FOUND)
        stored = self.state.list_automations(
            automation_ids=[owned.automation_id, foreign.automation_id],
            order_by="updated_at",
        )
        self.assertEqual(
            {item.automation_id: item.status for item in stored},
            {
                owned.automation_id: AutomationStatus.STOPPED,
                foreign.automation_id: AutomationStatus.ACTIVE,
            },
        )


@pytest.mark.parametrize(
    ("value", "expected"), [(None, 0.1), ("0.5", 0.5), ("0.01", 0.01), ("60", 60.0)]
)
def test_stream_replays_pages_polls_and_stops_on_disconnect(
    monkeypatch: pytest.MonkeyPatch, value: str | None, expected: float
) -> None:
    """Forward events and cursor markers, then poll from the last delivered seq."""
    monkeypatch.delenv("FLWR_USER_EVENTS_STREAM_INTERVAL", raising=False)
    if value is not None:
        monkeypatch.setenv("FLWR_USER_EVENTS_STREAM_INTERVAL", value)
    state = Mock(spec=LinkState)
    entries = [StreamEventsResponse(seq=seq) for seq in range(1, 5)]
    entries[0].event.type = "agent.created"
    entries[-1].event.type = "item.created"
    state.get_user_events.side_effect = [entries[:2], entries[2:3], [], [], entries[3:]]
    active = Mock(return_value=True)
    stream = stream_events(StreamEventsRequest(), _ACCOUNT, state, active)
    with patch(
        "flwr.superlink.servicer.control.control_handlers.time.sleep",
        side_effect=lambda _: monkeypatch.setenv(
            "FLWR_USER_EVENTS_STREAM_INTERVAL", "invalid"
        ),
    ) as sleep:
        assert [next(stream) for _ in entries] == entries
        active.return_value = False
        assert not list(stream)
    assert sleep.call_args_list == [call(expected), call(expected)]
    assert state.get_user_events.call_args_list == [
        call("alice", after_seq=0),
        call("alice", after_seq=2),
        call("alice", after_seq=3),
        call("alice", after_seq=3),
        call("alice", after_seq=3),
    ]


@pytest.mark.parametrize(
    "value", ["", "invalid", "0", "-1", "0.009", "60.1", "nan", "inf", "-inf"]
)
def test_stream_events_rejects_invalid_poll_interval(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """Reject invalid intervals before querying the feed or starting a stream."""
    monkeypatch.setenv("FLWR_USER_EVENTS_STREAM_INTERVAL", value)
    state = Mock(spec=LinkState)
    with pytest.raises(ValueError, match="FLWR_USER_EVENTS_STREAM_INTERVAL"):
        stream_events(StreamEventsRequest(), _ACCOUNT, state, lambda: True)
    state.get_user_events.assert_not_called()


@pytest.mark.parametrize("scope", ["federation", "agent"])
def test_list_connector_tools_returns_discovered_actions(scope: str) -> None:
    """Return owned actions while keeping OAuth credentials server-side."""
    connector = _connector_record(agent_id=UUID(int=1) if scope == "agent" else None)
    state = _connector_state(connector)
    state.get_agent.return_value = Mock()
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
                permission="allow_always",
            ),
            ConnectorTool(
                name="send_message",
                description="Send",
                action_type="write",
                permission="allow_always",
            ),
        ]
    )
    assert b"secret" not in response.SerializeToString()
    credentials.assert_called_once_with(connector, state)
    discover.assert_called_once_with(
        "slack", {"access_token": "secret"}, {"team": "example"}
    )


def test_list_connector_tools_distinguishes_empty_catalog_from_failure() -> None:
    """Keep a successful empty catalog distinct from a sanitized discovery error."""
    state = _connector_state(_connector_record())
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


@pytest.mark.parametrize("connector_id", [0, INT64_MAX_VALUE + 1])
def test_list_connector_tools_rejects_invalid_id(connector_id: int) -> None:
    """Reject IDs outside the stored connector range before querying state."""
    state = _connector_state(None)
    with pytest.raises(FlowerError) as error:
        control_handlers.list_connector_tools(
            ListConnectorToolsRequest(connector_id=connector_id), _ACCOUNT, state
        )
    assert error.value.code == ApiErrorCode.INVALID_CONNECTOR_REQUEST
    state.get_connector_by_id.assert_not_called()


@pytest.mark.parametrize("scope", ["missing", "federation", "agent"])
def test_list_connector_tools_hides_inaccessible_connections(scope: str) -> None:
    """Return the same error without loading credentials for unowned connections."""
    connector = (
        None
        if scope == "missing"
        else _connector_record(agent_id=UUID(int=1) if scope == "agent" else None)
    )
    state = _connector_state(connector)
    state.federation_manager.has_member.return_value = False
    state.get_agent.return_value = None
    with patch.object(control_handlers, "load_connector_credentials") as credentials:
        with pytest.raises(FlowerError) as error:
            control_handlers.list_connector_tools(
                ListConnectorToolsRequest(connector_id=7), _ACCOUNT, state
            )
    assert error.value.code == ApiErrorCode.CONNECTOR_NOT_FOUND
    assert error.value.public_details is None
    credentials.assert_not_called()
