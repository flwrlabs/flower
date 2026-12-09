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
"""Space persistence tests."""

from uuid import uuid4

import pytest

from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    AgentConfig,
    BootstrapResponse,
)
from flwr.proto.space_pb2 import SpaceParticipant  # pylint: disable=E0611
from flwr.server.superlink.linkstate.in_memory_linkstate import InMemoryLinkState
from flwr.server.superlink.linkstate.sql_linkstate import SqlLinkState
from flwr.supercore.constant import SpaceItemType
from flwr.supercore.object_store import ObjectStoreFactory
from flwr.superlink.federation import NoOpFederationManager

from . import CoreState


@pytest.fixture(name="state", params=["memory", "sqlite"])
def space_state(request: pytest.FixtureRequest) -> CoreState:
    """Provide in-memory and SQL state."""
    manager = NoOpFederationManager()
    object_store = ObjectStoreFactory().store()
    if request.param == "memory":
        return InMemoryLinkState(manager, object_store)
    state = SqlLinkState(":memory:", manager, object_store)
    state.initialize()
    return state


def test_create_space_requires_namespaced_id(state: CoreState) -> None:
    """Reject a caller-supplied ID without a namespace before inserting a Space."""
    with pytest.raises(ValueError, match="@owner/slug"):
        state.create_space(space_id="missing-owner", participants=[])


def test_space_slug_is_unique_within_exact_namespace(state: CoreState) -> None:
    """Reserve the slug across case variants and preserve the stored ID."""
    member = SpaceParticipant(flwr_aid="alice")
    state.create_space(space_id="@Team/Study", participants=[member])
    with pytest.raises(ValueError, match="Space ID already exists"):
        state.create_space(space_id="@Team/sTUDY", participants=[member])
    state.create_space(space_id="@team/study", participants=[member])
    assert {space.id for space in state.get_spaces("alice")} == {
        "@Team/Study",
        "@team/study",
    }


@pytest.mark.parametrize(
    ("original", "ascii_variant", "distinct"),
    [("École", "ÉCOLE", "école"), ("Straße", "STRAßE", "STRASSE")],
)
def test_only_ascii_letters_fold_in_space_slugs(
    state: CoreState, original: str, ascii_variant: str, distinct: str
) -> None:
    """Fold ASCII letters inside Unicode slugs and preserve other characters."""
    state.create_space(space_id=f"@team/{original}", participants=[])
    with pytest.raises(ValueError, match="Space ID already exists"):
        state.create_space(space_id=f"@team/{ascii_variant}", participants=[])
    state.create_space(space_id=f"@team/{distinct}", participants=[])


def test_create_and_list_spaces(state: CoreState) -> None:
    """Store explicit participants, deduplicate them, and filter listings."""
    agent = state.create_agent(
        flwr_aid="alice",
        handle="alice",
        config=AgentConfig(name="Research", app_spec="@flower/research"),
    )
    assert agent is not None
    personal = state.get_spaces("alice")[0]
    alice = SpaceParticipant(flwr_aid="alice")
    bob = SpaceParticipant(flwr_aid="bob")
    agent_participant = SpaceParticipant(agent_id=agent.id)
    first = state.create_space(
        space_id="@alice/shared", participants=[bob, agent_participant, alice, bob]
    )
    second = state.create_space(space_id="@alice/private", participants=[alice])
    empty = state.create_space(space_id="@alice/empty", participants=[])
    assert not empty.participants
    assert first.title == ""
    assert len(first.participants) == 3
    assert all(
        member in first.participants for member in [alice, bob, agent_participant]
    )
    assert [space.id for space in state.get_spaces("alice")] == [
        second.id,
        first.id,
        personal.id,
    ]
    assert [space.id for space in state.get_spaces("bob")] == [first.id]
    assert not state.get_spaces(agent.id)
    assert all(
        member in state.get_spaces("bob")[0].participants
        for member in [alice, bob, agent_participant]
    )


def test_latest_message(state: CoreState) -> None:
    """Summarize each space's newest message item without consuming history."""
    agent = state.create_agent(
        "alice", "alice", AgentConfig(name="Agent", app_spec="@flower/research")
    )
    assert agent is not None
    personal = state.get_spaces("alice")[0]
    assert personal.latest_message == ""
    alice = SpaceParticipant(flwr_aid="alice")
    bob = SpaceParticipant(flwr_aid="bob")
    author = SpaceParticipant(agent_id=agent.id)
    state.store_space_item(
        personal.id, SpaceItemType.MESSAGE, "Agent-only space", author
    )
    space_id = state.create_space(
        space_id="@alice/shared", participants=[alice, bob, author]
    ).id
    assert state.get_spaces("bob")[0].latest_message == ""
    first = state.store_space_item(
        space_id, SpaceItemType.MESSAGE, "First prompt", alice
    )
    previous = state.get_spaces("bob")[0]
    prompt = "  Follow up: €100.\nNext line.  "
    latest = state.store_space_item(space_id, SpaceItemType.MESSAGE, prompt, bob)
    reply = state.store_space_item(
        space_id, SpaceItemType.MESSAGE, "Agent reply", author
    )
    assert state.get_spaces("bob")[0].latest_message == "Agent reply"
    automation = state.store_space_item(space_id, SpaceItemType.AUTOMATION, "Scheduled")
    assert state.get_spaces("bob")[0].latest_message == "Agent reply"
    follow_up = state.store_space_item(space_id, SpaceItemType.MESSAGE, prompt, bob)
    assert (
        BootstrapResponse.FromString(state.get_bootstrap("bob").SerializeToString())
        .spaces[0]
        .latest_message
        == prompt
    )
    other = state.create_space(space_id="@alice/other", participants=[alice])
    state.store_space_item(other.id, SpaceItemType.MESSAGE, "Other space", alice)
    assert {space.id: space.latest_message for space in state.get_spaces("alice")} == {
        personal.id: "Agent-only space",
        space_id: prompt,
        other.id: "Other space",
    }
    assert previous.latest_message == "First prompt"
    assert state.get_space_items(space_id, alice, unread_only=True) == [
        first,
        latest,
        reply,
        automation,
        follow_up,
    ]


@pytest.mark.parametrize(
    "participant", [SpaceParticipant(), SpaceParticipant(agent_id=str(uuid4()))]
)
def test_invalid_initial_participants(
    state: CoreState, participant: SpaceParticipant
) -> None:
    """Reject invalid membership without creating a partial space."""
    with pytest.raises(ValueError):
        state.create_space(
            space_id="@alice/invalid",
            participants=[SpaceParticipant(flwr_aid="bob"), participant],
        )
    assert not state.get_spaces("alice")
    assert not state.get_spaces("bob")
