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
"""Tests for account-owned agents across CoreState implementations."""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Literal
from unittest.mock import patch
from uuid import UUID

import pytest
from google.protobuf.json_format import MessageToDict, ParseDict

from flwr.common.constant import Status, SubStatus
from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    Agent,
    AgentConfig,
    Automation,
    BootstrapResponse,
    StartRunRequest,
)
from flwr.proto.space_pb2 import SpaceParticipant  # pylint: disable=E0611
from flwr.server.superlink.linkstate.in_memory_linkstate import InMemoryLinkState
from flwr.server.superlink.linkstate.sql_linkstate import SqlLinkState
from flwr.supercore.constant import AutomationStatus, EventType, TaskType
from flwr.supercore.date import now
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.fab import Fab
from flwr.supercore.object_store import ObjectStoreFactory
from flwr.supercore.state.schema.corestate_models import Agent as AgentModel
from flwr.supercore.state.schema.corestate_models import AgentConfig as AgentConfigModel
from flwr.superlink.federation import NoOpFederationManager

from . import CoreState


@pytest.fixture(name="state", params=["in-memory", ":memory:", "sqlite"])
def corestate_fixture(request: pytest.FixtureRequest, tmp_path: Path) -> CoreState:
    """Provide in-memory and SQL state."""
    manager = NoOpFederationManager()
    object_store = ObjectStoreFactory().store()
    if request.param == "in-memory":
        return InMemoryLinkState(manager, object_store)
    state = SqlLinkState(
        database_path=(
            ":memory:" if request.param == ":memory:" else str(tmp_path / "state.db")
        ),
        federation_manager=manager,
        object_store=object_store,
    )
    state.initialize()
    return state


def test_create_and_list_agents(state: CoreState) -> None:
    """Store configuration and timestamps, allow duplicate names, and isolate owners."""
    assert state.list_agents("alice") == []
    config = AgentConfig(
        name="Research Agent",
        app_spec="@flower/research==1.2.3",
        title="Researcher",
        description="Investigate and cite sources.",
        avatar="robot",
        color="sky",
    )
    minimal_config = AgentConfig(name="Research Agent", app_spec="@flower/research")
    first = state.create_agent(flwr_aid="alice", config=config)
    other = state.create_agent(flwr_aid="bob", config=minimal_config)
    second = state.create_agent(flwr_aid="alice", config=config)

    assert first is not None and other is not None and second is not None
    assert 0 < int(first.id) < int(other.id) < int(second.id)
    assert first.config == config
    assert first.config_version == other.config_version == second.config_version == 1
    assert other.config == minimal_config
    assert first.created_at and first.updated_at == first.created_at
    assert state.list_agents("alice") == [first, second]
    assert state.list_agents("bob") == [other]
    assert state.get_agent("alice", int(first.id)) == first
    assert state.get_agent("bob", int(first.id)) is None
    assert state.get_agent("alice", int(other.id)) is None
    assert state.list_agents("unknown") == []
    assert state.list_agents("") == []


def test_create_agent_creates_space(state: CoreState) -> None:
    """Each new agent gets an empty Space containing only itself and its creator."""
    config = AgentConfig(name="Research", app_spec="@flower/research")
    agents = [state.create_agent("alice", config) for _ in range(2)]
    spaces = state.get_spaces("alice")
    assert len(spaces) == 2 and spaces[0].id != spaces[1].id
    for agent in agents:
        assert agent is not None
        member = SpaceParticipant(agent_id=agent.id)
        space = next(space for space in spaces if member in space.participants)
        assert agent.default_space_id == space.id
        assert len(space.participants) == 2
        assert SpaceParticipant(flwr_aid="alice") in space.participants
        assert space.title == ""
        assert (
            state.get_space_items(UUID(space.id), SpaceParticipant(flwr_aid="alice"))
            == []
        )
    assert state.get_spaces("bob") == []
    assert not state.get_tasks()


def test_get_default_space_is_owner_scoped(state: CoreState) -> None:
    """Resolve the recorded default even if an agent joins another Space."""
    agent = state.create_agent("alice", AgentConfig(name="Agent", app_spec="@test/app"))
    assert agent is not None
    default_space_id = UUID(state.get_spaces("alice")[0].id)
    state.create_space(
        participants=[
            SpaceParticipant(flwr_aid="alice"),
            SpaceParticipant(agent_id=agent.id),
        ]
    )

    assert state.get_default_space("alice", int(agent.id)) == default_space_id
    assert state.get_default_space("bob", int(agent.id)) is None
    assert state.get_default_space("alice", int(agent.id) + 1) is None


@pytest.mark.parametrize(
    "field", ["flwr_aid", "name", "app_spec", "title", "description"]
)
def test_create_agent_rejects_empty_fields(state: CoreState, field: str) -> None:
    """Reject invalid creation without storing an agent."""
    values = {
        "name": "Research Agent",
        "app_spec": "@flower/research",
    }
    flwr_aid = "alice"
    if field == "flwr_aid":
        flwr_aid = ""
    else:
        values[field] = ""

    assert state.create_agent(flwr_aid=flwr_aid, config=AgentConfig(**values)) is None
    assert state.list_agents("alice") == []
    assert state.list_agents("") == []
    assert state.get_spaces("alice") == []


@pytest.fixture(name="agent")
def agent_fixture(state: CoreState) -> Agent:
    """Provide an owned agent with every editable field populated."""
    agent = state.create_agent(
        "alice",
        AgentConfig(
            name="Research",
            app_spec="@test/app",
            title="Researcher",
            description="Cite sources.",
            avatar="robot",
            color="sky",
        ),
    )
    assert agent is not None
    return agent


def test_delete_agent(state: CoreState, agent: Agent) -> None:
    """Archive only owned agents, emit one event, and roll back event failures."""
    agent_id = int(agent.id)
    cursor = state.get_bootstrap("alice").cursor
    assert not state.delete_agent("bob", agent_id)
    assert not state.delete_agent("alice", agent_id + 1)
    with patch.object(state, "store_event", side_effect=RuntimeError("event failed")):
        with pytest.raises(RuntimeError, match="event failed"):
            state.delete_agent("alice", agent_id)
    assert state.get_agent("alice", agent_id) == agent

    assert state.delete_agent("alice", agent_id)
    assert state.get_agent("alice", agent_id) is None
    assert not state.list_agents("alice")
    assert state.update_agent("alice", agent_id, 1, agent.config) is None
    assert state.delete_agent("alice", agent_id)
    events = state.get_user_events("alice", cursor)
    assert len(events) == 1 and events[0].event.type == EventType.AGENT_DELETED
    assert events[0].event.payload["id"] == agent.id
    if isinstance(state, SqlLinkState):
        with state.session() as session:
            model = session.get(AgentModel, agent_id)
            assert model is not None and model.deleted_at is not None
            assert session.get(AgentConfigModel, (agent_id, 1)) is not None
    else:
        assert isinstance(state, InMemoryLinkState)
        assert state.agent_store["alice"][agent_id].config == agent.config
        assert agent_id in state.deleted_agent_store


@pytest.mark.parametrize("running", [False, True])
def test_delete_agent_stops_activity(
    state: CoreState, agent: Agent, running: bool
) -> None:
    """Stop queued or running work and schedules, removing only owned connectors."""
    agent_id = int(agent.id)
    assert isinstance(state, (InMemoryLinkState, SqlLinkState))
    other = state.create_agent("bob", agent.config)
    assert other is not None
    connector_id = state.create_connector(None, "slack", "{}", "{}", "alice", agent_id)
    other_connector = state.create_connector(
        None, "slack", "{}", "{}", "bob", int(other.id)
    )
    assert connector_id is not None and other_connector is not None
    automation = state.store_automation(
        flwr_aid="alice",
        agent_id=agent_id,
        start_run_request=StartRunRequest(user_prompt="Do work"),
        next_run_at=now().isoformat(),
        title="Daily summary",
    )
    create_run = partial(
        state.create_run,
        "test/app",
        "1.0",
        state.store_fab(Fab("", b"app", {})),
        {},
        None,
        None,
        None,
        TaskType.AGENT_APP,
        space_id=UUID(agent.default_space_id),
        agent_id=agent_id,
    )
    run_id = create_run()
    task_id = state.get_run(run_ids=[run_id])[0].primary_task_id
    assert task_id is not None
    token = None
    if running:
        token = state.claim_task(task_id)
        assert token is not None
        assert state.activate_task(task_id)

    cursor = state.get_bootstrap("alice").cursor
    assert state.delete_agent("alice", agent_id)
    assert create_run() == 0
    task = state.get_tasks(task_ids=[task_id])[0]
    assert (task.status.status, task.status.sub_status) == (
        Status.FINISHED,
        SubStatus.STOPPED,
    )
    if token is not None:
        assert state.get_task_by_token(token) is None
    assert state.get_connector_by_id(connector_id) is None
    assert state.get_connector_by_id(other_connector) is not None
    assert state.create_connector(None, "slack", "{}", "{}", "alice", agent_id) is None
    automation = state.list_automations(
        automation_ids=[automation.automation_id], order_by="updated_at"
    )[0]
    assert automation.status == AutomationStatus.STOPPED
    updates = [
        entry.event
        for entry in state.get_user_events("alice", cursor)
        if entry.event.type == EventType.AUTOMATION_UPDATED
    ]
    assert len(updates) == 1
    assert ParseDict(dict(updates[0].payload), Automation()) == automation
    assert not state.get_bootstrap("alice").automations


def test_update_agent(state: CoreState, agent: Agent) -> None:
    """Publish current metadata and an event while retaining identity and snapshots."""
    agent_id = int(agent.id)
    cursor = state.get_bootstrap("alice").cursor
    config = AgentConfig(
        name="Reviewer",
        app_spec=agent.config.app_spec,
        title="Reviewer",
        description="Review changes.",
        avatar="owl",
        color="violet",
    )
    updated = state.update_agent("alice", agent_id, 1, config)

    assert updated is not None and updated.config_version == 2
    assert updated.config == config
    assert updated.id == agent.id
    assert updated.default_space_id == agent.default_space_id
    assert state.list_agents("alice") == [updated]
    events = state.get_user_events("alice", cursor)
    assert len(events) == 1 and events[0].event.type == EventType.AGENT_UPDATED
    assert dict(events[0].event.payload) == MessageToDict(
        updated, preserving_proto_field_name=True
    )
    assert not state.get_user_events("bob")
    if isinstance(state, SqlLinkState):
        with state.session() as session:
            original = session.get(AgentConfigModel, (agent_id, 1))
            assert original is not None and original.name == agent.config.name
    else:
        assert isinstance(state, InMemoryLinkState)
        assert state.agent_config_store[(agent_id, 1)] == agent.config
    config = AgentConfig(
        name="Reviewer", app_spec=agent.config.app_spec, title="", description=""
    )
    cleared = state.update_agent("alice", agent_id, 2, config)
    assert cleared is not None and cleared.config_version == 3
    assert cleared.config == AgentConfig(name=config.name, app_spec=config.app_spec)
    cursor = state.get_bootstrap("alice").cursor
    with pytest.raises(FlowerError) as exc:
        state.update_agent("alice", agent_id, 2, config)
    assert exc.value.code == ApiErrorCode.AGENT_CONFIG_VERSION_CONFLICT
    assert state.get_agent("alice", agent_id) == cleared
    assert not state.get_user_events("alice", cursor)


def test_update_agent_rejects_invalid_writes(state: CoreState, agent: Agent) -> None:
    """Reject foreign agents, missing agents, blank names, and AgentApp changes."""
    agent_id = int(agent.id)
    cursor = state.get_bootstrap("alice").cursor
    assert state.update_agent("bob", agent_id, 2, agent.config) is None
    assert state.update_agent("alice", agent_id + 1, 1, agent.config) is None
    for config in (
        AgentConfig(name=" \t", app_spec="@test/app"),
        AgentConfig(name="Updated", app_spec="@other/app"),
    ):
        with pytest.raises(ValueError):
            state.update_agent("alice", agent_id, 1, config)
    assert state.get_agent("alice", agent_id) == agent
    assert not state.get_user_events("alice", cursor)
    assert not state.get_user_events("bob")


def test_update_agent_rolls_back_when_event_fails(
    state: CoreState, agent: Agent
) -> None:
    """Keep the prior head and discard the new snapshot if the event cannot be saved."""
    agent_id = int(agent.id)
    cursor = state.get_bootstrap("alice").cursor
    with patch.object(state, "store_event", side_effect=RuntimeError("event failed")):
        with pytest.raises(RuntimeError, match="event failed"):
            state.update_agent("alice", agent_id, 1, agent.config)

    assert state.get_agent("alice", agent_id) == agent
    assert not state.get_user_events("alice", cursor)
    updated = state.update_agent("alice", agent_id, 1, agent.config)
    assert updated is not None and updated.config_version == 2


def test_bootstrap_agent_automations(state: CoreState, agent: Agent) -> None:
    """Include every schedule status for owned active Agents, excluding shared ones."""
    other = state.create_agent("bob", agent.config)
    second = state.create_agent("alice", agent.config)
    assert other is not None and second is not None
    state.create_space(
        participants=[
            SpaceParticipant(flwr_aid="alice"),
            SpaceParticipant(flwr_aid="bob"),
            SpaceParticipant(agent_id=agent.id),
        ]
    )
    store = partial(
        state.store_automation,
        start_run_request=StartRunRequest(user_prompt="Do work"),
        next_run_at=now().isoformat(),
        title="Daily summary",
    )
    active = store(flwr_aid="alice", agent_id=int(agent.id))
    stopped = store(flwr_aid="alice", agent_id=int(agent.id))
    failed = store(flwr_aid="alice", agent_id=int(second.id))
    assert state.stop_automation(stopped.automation_id)
    assert state.finish_automation(failed.automation_id, status=AutomationStatus.FAILED)
    other_schedule = store(flwr_aid="bob", agent_id=int(other.id))
    federation = store(flwr_aid="alice", federation_id="test", series_id=123)
    assert state.stop_automation(federation.automation_id)

    snapshot = BootstrapResponse.FromString(
        state.get_bootstrap("alice").SerializeToString()
    )
    assert {a.automation_id for a in snapshot.automations} == {
        active.automation_id,
        stopped.automation_id,
        failed.automation_id,
    }
    assert list(snapshot.automations) == list(
        state.list_automations(
            agent_ids=[int(agent.id), int(second.id)], order_by="updated_at"
        )
    )
    assert list(state.get_bootstrap("bob").automations) == [other_schedule]
    assert not state.get_bootstrap("unknown").automations
    events = state.get_user_events("alice")
    assert all(
        e.event.payload["automation_id"] != str(federation.automation_id)
        for e in events
        if e.event.type.startswith("automation.")
    )
    assert not state.get_user_events("alice", snapshot.cursor)


@pytest.mark.parametrize(
    "terminal",
    [AutomationStatus.COMPLETED, AutomationStatus.FAILED, AutomationStatus.STOPPED],
)
def test_agent_automation_events(
    state: CoreState,
    agent: Agent,
    terminal: Literal[
        AutomationStatus.COMPLETED, AutomationStatus.FAILED, AutomationStatus.STOPPED
    ],
) -> None:
    """Replay full creation, claim and terminal metadata only to the owner."""
    cursor = state.get_bootstrap("alice").cursor
    automation = state.store_automation(
        flwr_aid="alice",
        agent_id=int(agent.id),
        start_run_request=StartRunRequest(user_prompt="Do work"),
        next_run_at=now().isoformat(),
        max_runs=1,
        title="Daily summary",
    )
    created = Automation()
    created.CopyFrom(automation)
    assert not state.finish_automation(
        automation.automation_id, status=AutomationStatus.COMPLETED
    )
    assert state.advance_automation(
        automation.automation_id,
        previous_next_run_at=created.next_run_at,
        next_run_at=None,
    )
    claimed = state.list_automations(
        automation_ids=[automation.automation_id], order_by="updated_at"
    )[0]
    assert claimed.remaining_runs == 0
    if terminal == AutomationStatus.STOPPED:
        assert state.stop_automation(automation.automation_id)
    else:
        assert state.finish_automation(automation.automation_id, status=terminal)
        assert not state.finish_automation(automation.automation_id, status=terminal)
    assert not state.stop_automation(automation.automation_id)
    assert not state.advance_automation(
        automation.automation_id,
        previous_next_run_at=created.next_run_at,
        next_run_at=None,
    )
    finished = state.get_bootstrap("alice").automations[0]
    events = state.get_user_events("alice", cursor)
    assert [e.event.type for e in events] == [
        EventType.AUTOMATION_CREATED,
        EventType.AUTOMATION_UPDATED,
        EventType.AUTOMATION_UPDATED,
    ]
    assert [ParseDict(dict(e.event.payload), Automation()) for e in events] == [
        created,
        claimed,
        finished,
    ]
    assert finished.status == terminal
    assert [e.seq for e in events] == [cursor + 1, cursor + 2, cursor + 3]
    assert all(not e.event.HasField("space_id") for e in events)
    assert not state.get_user_events("bob")


@pytest.mark.parametrize("operation", ["create", "advance", "stop", "finish"])
def test_agent_automation_event_failure(
    state: CoreState, agent: Agent, operation: str
) -> None:
    """Keep the stored schedule and cursor unchanged if its event cannot be saved."""
    store = partial(
        state.store_automation,
        flwr_aid="alice",
        agent_id=int(agent.id),
        start_run_request=StartRunRequest(user_prompt="Do work"),
        next_run_at=now().isoformat(),
        max_runs=1,
        title="Daily summary",
    )
    automation = store()
    before = state.get_bootstrap("alice")
    mutations: dict[str, Callable[[], object]] = {
        "create": store,
        "advance": partial(
            state.advance_automation,
            automation.automation_id,
            previous_next_run_at=automation.next_run_at,
            next_run_at=None,
        ),
        "stop": partial(state.stop_automation, automation.automation_id),
        "finish": partial(
            state.finish_automation,
            automation.automation_id,
            status=AutomationStatus.FAILED,
        ),
    }
    with patch.object(state, "store_event", side_effect=RuntimeError("event failed")):
        with pytest.raises(RuntimeError, match="event failed"):
            mutations[operation]()
    assert state.get_bootstrap("alice") == before
    assert not state.get_user_events("alice", before.cursor)
