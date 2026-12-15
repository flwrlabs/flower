# Copyright 2026 Flower Labs GmbH. All Rights Reserved.
"""Share SQL event journal writes between state and optional extensions."""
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

from collections.abc import Sequence
from uuid import UUID, uuid4

from google.protobuf.json_format import MessageToDict
from google.protobuf.message import Message
from sqlalchemy import insert, select
from sqlalchemy.dialects.postgresql import Insert as PostgresInsert
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import Insert as SQLiteInsert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from flwr.supercore.date import now
from flwr.supercore.sql_mixin import SqlMixin
from flwr.supercore.state.schema.corestate_models import Event as EventModel
from flwr.supercore.state.schema.corestate_models import SpaceParticipantTable
from flwr.supercore.state.schema.corestate_models import UserEvent as UserEventModel
from flwr.supercore.state.schema.corestate_models import (
    UserEventFeed as UserEventFeedModel,
)


def store_sql_event(
    state: SqlMixin,
    event_type: str,
    payload: Message,
    recipients: Sequence[str] | None = None,
    space_id: str | None = None,
) -> UUID:
    """Store an event and its recipient deliveries in the owning SQL session."""
    with state.session() as session:
        return store_sql_event_in_session(
            session, event_type, payload, recipients, space_id
        )


def store_sql_event_in_session(
    session: Session,
    event_type: str,
    payload: Message,
    recipients: Sequence[str] | None = None,
    space_id: str | None = None,
) -> UUID:
    """Append an event and its deliveries inside the caller's transaction."""
    # Use the caller's database dialect to allocate the next recipient sequence.
    dialect = session.get_bind(mapper=UserEventFeedModel).dialect.name
    insert_feed: SQLiteInsert | PostgresInsert
    if dialect == "sqlite":
        insert_feed = sqlite_insert(UserEventFeedModel)
    elif dialect == "postgresql":
        insert_feed = postgresql_insert(UserEventFeedModel)
    else:
        raise NotImplementedError(f"Unsupported event journal dialect: {dialect!r}")

    event_id = uuid4()
    # Resolve membership only when the caller has not supplied recipients.
    if recipients is None:
        if space_id is None:
            raise ValueError("Provide recipients or a space_id")
        recipients = session.scalars(
            select(SpaceParticipantTable.c.flwr_aid).where(
                SpaceParticipantTable.c.space_id == space_id,
                SpaceParticipantTable.c.flwr_aid.is_not(None),
            )
        ).all()
    # Store one immutable snapshot shared by its recipient deliveries.
    session.execute(
        insert(EventModel).values(
            event_id=event_id,
            type=event_type,
            space_id=space_id,
            payload=MessageToDict(payload, preserving_proto_field_name=True),
            created_at=now(),
        )
    )
    # Advance each feed and append its delivery in the same transaction.
    for user_id in sorted(set(recipients)):
        seq = session.execute(
            insert_feed.values(user_id=user_id, last_seq=1)
            .on_conflict_do_update(
                index_elements=[UserEventFeedModel.user_id],
                set_={"last_seq": UserEventFeedModel.last_seq + 1},
            )
            .returning(UserEventFeedModel.last_seq)
        ).scalar_one()
        session.execute(
            insert(UserEventModel).values(user_id=user_id, seq=seq, event_id=event_id)
        )
    return event_id
