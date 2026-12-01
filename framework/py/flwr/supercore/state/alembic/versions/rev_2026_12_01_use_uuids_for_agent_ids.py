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
"""Use UUIDs for Agent IDs.

Revision ID: a274981eb53f
Revises: 28579cfada87
Create Date: 2026-12-01 10:05:59.508976
"""
from collections.abc import Sequence
from uuid import uuid4

import sqlalchemy as sa
from alembic import op

# pylint: disable=no-member

# revision identifiers, used by Alembic.
revision: str = "a274981eb53f"
down_revision: str | Sequence[str] | None = "28579cfada87"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_TABLES = (
    "agent",
    "agent_config",
    "automation",
    "compacted_contexts",
    "connector",
    "connector_oauth_session",
    "run",
    "space_item",
    "space_participant",
)


def upgrade() -> None:
    """Assign one UUID per existing Agent and update its relational references."""
    bind = op.get_bind()
    sqlite = bind.dialect.name == "sqlite"
    if sqlite:
        # Start SQLite's write transaction before DDL, even if there are no Agents.
        op.execute("UPDATE agent SET agent_id = agent_id WHERE 0")

    # Adding the staging columns also locks the tables on PostgreSQL until commit.
    for name in _TABLES:
        op.add_column(name, sa.Column("new_agent_id", sa.Uuid()))
    metadata = sa.MetaData()
    metadata.reflect(bind, only=_TABLES)

    if sqlite:
        # Alembic rebuilds tables on SQLite. Keep the Agent/config cycle deferred
        # and preserve the high-water marks even if the last allocated ID was deleted.
        op.execute("PRAGMA defer_foreign_keys = ON")
        sequences = bind.execute(
            sa.text(
                "SELECT name, seq FROM sqlite_sequence "
                "WHERE name IN ('space_item', 'connector')"
            )
        ).all()
    else:
        # PostgreSQL requires dropping the referencing FKs and the old serial default.
        constraints = [
            fk
            for name in _TABLES
            for fk in metadata.tables[name].foreign_key_constraints
            if "agent_id" in fk.column_keys
        ]
        for fk in constraints:
            bind.execute(sa.schema.DropConstraint(fk))
        op.alter_column("agent", "agent_id", server_default=None)
        bind.execute(
            sa.schema.DropSequence(sa.Sequence("agent_agent_id_seq"), if_exists=True)
        )

    _backfill_agent_ids(metadata)

    # Preserve the existing key, index and constraint definitions on agent_id.
    for name in _TABLES:
        table = metadata.tables[name]
        with op.batch_alter_table(
            name,
            copy_from=table,
            table_kwargs={"sqlite_autoincrement": name in ("space_item", "connector")},
        ) as batch:
            batch.alter_column(
                "agent_id", type_=sa.Uuid(), postgresql_using="new_agent_id"
            )
        if sqlite:
            # SQLite copies the old column during the rebuild. Apply the staged
            # UUIDs now that the primary key can hold them.
            op.execute(
                table.update()
                .where(table.c.new_agent_id.is_not(None))
                .values(agent_id=table.c.new_agent_id)
            )
        op.drop_column(name, "new_agent_id")

    if sqlite:
        for name, seq in sequences:
            bind.execute(
                sa.text("UPDATE sqlite_sequence SET seq=:seq WHERE name=:name"),
                {"name": name, "seq": seq},
            )
        if violation := bind.execute(sa.text("PRAGMA foreign_key_check")).first():
            raise RuntimeError(
                f"Foreign key violation after Agent ID migration: {violation}"
            )
        op.execute("PRAGMA defer_foreign_keys = OFF")
    else:
        for fk in constraints:
            bind.execute(sa.schema.AddConstraint(fk))


def _backfill_agent_ids(metadata: sa.MetaData) -> None:
    # The Agent table itself holds the mapping until every reference is filled.
    bind = op.get_bind()
    agent = metadata.tables["agent"]
    ids = [
        {"old_id": old_id, "new_id": uuid4()}
        for old_id in bind.scalars(sa.select(agent.c.agent_id))
    ]
    if ids:
        bind.execute(
            agent.update()
            .where(agent.c.agent_id == sa.bindparam("old_id"))
            .values(new_agent_id=sa.bindparam("new_id", type_=sa.Uuid())),
            ids,
        )
    for name in _TABLES:
        if name != "agent":
            table = metadata.tables[name]
            op.execute(
                table.update()
                .where(table.c.agent_id == agent.c.agent_id)
                .values(new_agent_id=agent.c.new_agent_id)
            )


def downgrade() -> None:
    """Reject downgrades because the numeric-to-UUID mapping is temporary."""
    raise NotImplementedError(
        "Restoring numeric Agent IDs requires a pre-upgrade backup."
    )
