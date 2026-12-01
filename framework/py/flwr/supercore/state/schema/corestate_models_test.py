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
"""Tests for CoreState declarative models."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from flwr.supercore.constant import SpaceItemType
from flwr.supercore.state.schema.corestate_models import (
    Event,
    FlwrBase,
    Notification,
    Task,
    TaskLogsTable,
)
from flwr.supercore.state.schema.corestate_tables import create_corestate_metadata
from flwr.supercore.typing import JSONObject

_EXISTING_AGENT_ID = uuid4()

CORESTATE_TABLE_NAMES = {
    "nonce_store",
    "fab",
    "file",
    "file_revision",
    "message",
    "agent",
    "agent_config",
    "space",
    "space_participant",
    "space_item",
    "events",
    "user_events",
    "user_event_feeds",
    "notifications",
    "run_series",
    "compacted_contexts",
    "series_context",
    "series_runs",
    "automation",
    "federation_app",
    "connector",
    "connector_oauth_session",
    "run_connector",
    "task",
    "task_event",
    "task_message",
    "task_logs",
    "object_push_sessions",
    "object_push_session_roots",
    "object_push_session_pending",
    "task_usage",
}


def test_declarative_metadata_covers_all_mappable_core_tables() -> None:
    """Ensure CoreState metadata is fully defined by model metadata."""
    core_table_names = set(create_corestate_metadata().tables)
    model_table_names = set(FlwrBase.metadata.tables)

    assert model_table_names == CORESTATE_TABLE_NAMES
    assert core_table_names == model_table_names


def test_task_mapper_uses_task_id_as_identity_key() -> None:
    """Ensure the mapper-only primary key uses the existing unique task_id column."""
    assert [column.name for column in Task.__mapper__.primary_key] == ["task_id"]


def test_event_payload_round_trips_nested_json() -> None:
    """Map and persist recursive JSON values through the Event ORM model."""
    payload: JSONObject = {
        "nested": {"values": [None, True, 42, 1.5, "text", {"items": []}]},
    }
    engine = create_engine("sqlite:///:memory:")
    FlwrBase.metadata.tables["events"].create(engine)
    event_id = uuid4()

    with Session(engine) as session:
        session.add(
            Event(
                event_id=event_id,
                type="test",
                payload=payload,
                created_at=datetime.now(UTC),
            )
        )
        session.commit()

    with Session(engine) as session:
        event = session.get(Event, event_id)
        assert event is not None
        assert event.payload == payload


@pytest.mark.parametrize("author_type", ["agent", "user"])
def test_notification_round_trips_content_and_inbox_state(author_type: str) -> None:
    """Preserve shared content while changing read and archive state independently."""
    engine = create_engine("sqlite:///:memory:")
    FlwrBase.metadata.tables["notifications"].create(engine)
    timestamp = datetime.now(UTC)
    author_id = UUID(int=1)
    data: JSONObject = {
        "target": {"invitation_id": "invitation", "federation_id": "@user/fed"},
        "display": {"name": "Research", "values": [None, True, 42, 1.5]},
    }

    with Session(engine) as session:
        notification = Notification(
            author_id=author_id,
            author_type=author_type,
            recipient_user_id="account|recipient",
            type="invitation_received",
            title="Invitation to Research",
            body="You have been invited to join Research.",
            data=data,
            created_at=timestamp,
        )
        session.add(notification)
        session.commit()
        notification_id = notification.id
        assert isinstance(notification_id, UUID)

    with Session(engine) as session:
        stored = session.get(Notification, notification_id)
        assert stored is not None
        assert stored.author_id == author_id
        assert stored.author_type == author_type
        assert stored.recipient_user_id == "account|recipient"
        assert stored.type == "invitation_received"
        assert stored.title == "Invitation to Research"
        assert stored.body == "You have been invited to join Research."
        assert stored.data == data
        assert stored.created_at == timestamp
        assert stored.created_at.tzinfo is UTC
        assert stored.read_at is None
        assert stored.archived_at is None

    for read_at, archived_at in [
        (timestamp, None),
        (timestamp, timestamp),
        (None, timestamp),
        (None, None),
    ]:
        with Session(engine) as session:
            stored = session.get(Notification, notification_id)
            assert stored is not None
            stored.read_at = read_at
            stored.archived_at = archived_at
            session.commit()

        with Session(engine) as session:
            stored = session.get(Notification, notification_id)
            assert stored is not None
            assert stored.read_at == read_at
            assert stored.archived_at == archived_at


@pytest.mark.parametrize("author_type", ["system", ""])
def test_notification_rejects_unsupported_author_type(author_type: str) -> None:
    """Only agent and user identities can author notifications."""
    engine = create_engine("sqlite:///:memory:")
    table = FlwrBase.metadata.tables["notifications"]
    table.create(engine)

    with engine.begin() as conn:
        with pytest.raises(IntegrityError, match="ck_notifications_author_type"):
            conn.execute(
                table.insert().values(
                    author_id=UUID(int=1),
                    author_type=author_type,
                    recipient_user_id="account|recipient",
                    type="invitation_received",
                    title="Invitation",
                    body="You have been invited.",
                    data={},
                    created_at=datetime.now(UTC),
                )
            )


def test_connector_uses_incrementing_id_and_allows_multiple_provider_accounts() -> None:
    """Ensure connectors use an ID without provider-level uniqueness."""
    table = FlwrBase.metadata.tables["connector"]

    assert [column.name for column in table.primary_key.columns] == ["connector_id"]
    assert table.c.connector_id.autoincrement is True
    for column_name in ("created_at", "created_by"):
        assert table.c[column_name].nullable is False
    for column_name in ("federation_id", "agent_id", "deleted_at", "deleted_by"):
        assert table.c[column_name].nullable is True


@pytest.mark.parametrize("table_name", ["connector", "connector_oauth_session"])
@pytest.mark.parametrize(
    ("federation_id", "agent_id", "error"),
    [
        ("@user/fed", None, None),
        (None, _EXISTING_AGENT_ID, None),
        (None, None, "CHECK constraint failed"),
        ("@user/fed", _EXISTING_AGENT_ID, "CHECK constraint failed"),
        (None, uuid4(), "FOREIGN KEY constraint failed"),
    ],
)
def test_connector_requires_exactly_one_existing_owner(
    table_name: str,
    federation_id: str | None,
    agent_id: UUID | None,
    error: str | None,
) -> None:
    """Accept one owner and require agent owners to reference an existing agent."""
    table = FlwrBase.metadata.tables[table_name]
    agent_table = FlwrBase.metadata.tables["agent"]
    config_table = FlwrBase.metadata.tables["agent_config"]
    space_id = uuid4()
    space_table = FlwrBase.metadata.tables["space"]
    timestamp = datetime.now(UTC)
    values: dict[str, object] = {
        "federation_id": federation_id,
        "agent_id": agent_id,
        "connector_ref": "slack",
        "created_at": timestamp,
    }
    if table_name == "connector":
        values.update(credentials_json="{}", config_json="{}", created_by="user")
    else:
        values.update(
            oauth_session_id="session",
            flwr_aid="user",
            state="state",
            redirect_uri="http://localhost/callback",
            expires_at=timestamp,
        )

    engine = create_engine("sqlite:///:memory:")
    with engine.begin() as conn:
        conn.exec_driver_sql("PRAGMA foreign_keys=ON")
        space_table.create(conn)
        agent_table.create(conn)
        config_table.create(conn)
        table.create(conn)
        conn.execute(
            space_table.insert().values(id=space_id, created_at=timestamp, title="")
        )
        conn.execute(
            agent_table.insert().values(
                agent_id=_EXISTING_AGENT_ID,
                flwr_aid="user",
                app_spec="@user/app",
                config_version=1,
                default_space_id=space_id,
                created_at=timestamp,
                updated_at=timestamp,
            )
        )
        conn.execute(
            config_table.insert().values(
                agent_id=_EXISTING_AGENT_ID,
                version=1,
                name="Agent",
                created_at=timestamp,
            )
        )
        if error is None:
            conn.execute(table.insert().values(**values))
        else:
            with pytest.raises(IntegrityError, match=error):
                conn.execute(table.insert().values(**values))


def test_task_logs_table_remains_unmapped_without_unique_identity_key() -> None:
    """Ensure keyless task_logs stays a table, not an ORM mapper."""
    assert "task_logs" in create_corestate_metadata().tables
    assert TaskLogsTable.primary_key.columns.values() == []


@pytest.mark.parametrize(
    ("flwr_aid", "agent_id", "valid"),
    [
        ("user", None, True),
        (None, uuid4(), True),
        (None, None, False),
        ("user", uuid4(), False),
    ],
)
def test_space_requires_exactly_one_identity(
    flwr_aid: str | None,
    agent_id: UUID | None,
    valid: bool,
) -> None:
    """Accept either identity and reject both or neither for participants."""
    table = FlwrBase.metadata.tables["space_participant"]
    engine = create_engine("sqlite:///:memory:")
    table.create(engine)
    values: dict[str, object] = {
        "space_id": uuid4(),
        "flwr_aid": flwr_aid,
        "agent_id": agent_id,
    }
    with engine.begin() as conn:
        if valid:
            conn.execute(table.insert().values(**values))
        else:
            with pytest.raises(IntegrityError, match="CHECK constraint failed"):
                conn.execute(table.insert().values(**values))


@pytest.mark.parametrize(
    ("item_type", "flwr_aid", "agent_id", "valid"),
    [
        (SpaceItemType.MESSAGE, "user", None, True),
        (SpaceItemType.MESSAGE, None, uuid4(), True),
        (SpaceItemType.MESSAGE, None, None, False),
        (SpaceItemType.MESSAGE, "user", uuid4(), False),
        (SpaceItemType.AUTOMATION, None, None, True),
        (SpaceItemType.AUTOMATION, "user", None, False),
    ],
)
def test_space_item_requires_author_only_for_messages(
    item_type: SpaceItemType,
    flwr_aid: str | None,
    agent_id: UUID | None,
    valid: bool,
) -> None:
    """Keep message authors while allowing system-created automation items."""
    table = FlwrBase.metadata.tables["space_item"]
    engine = create_engine("sqlite:///:memory:")
    table.create(engine)
    values = {
        "space_id": uuid4(),
        "type": item_type,
        "flwr_aid": flwr_aid,
        "agent_id": agent_id,
        "created_at": datetime.now(UTC),
        "content": "Hello",
    }

    with engine.begin() as conn:
        if valid:
            conn.execute(table.insert().values(**values))
        else:
            with pytest.raises(IntegrityError, match="CHECK constraint failed"):
                conn.execute(table.insert().values(**values))
