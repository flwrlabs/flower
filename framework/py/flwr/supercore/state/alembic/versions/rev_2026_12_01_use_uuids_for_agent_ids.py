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
from uuid import UUID, uuid4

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
    """Assign UUIDs to existing Agents."""
    _migrate_agent_ids(sa.Uuid())


def downgrade() -> None:
    """Assign fresh integer IDs and restore automatic allocation for new Agents."""
    _migrate_agent_ids(sa.BigInteger())


def _migrate_agent_ids(key_type: sa.Uuid[UUID] | sa.BigInteger) -> None:
    bind = op.get_bind()
    sqlite = bind.dialect.name == "sqlite"
    to_uuid = isinstance(key_type, sa.Uuid)
    if sqlite:
        # Start SQLite's write transaction before DDL, even if there are no Agents.
        op.execute("UPDATE agent SET agent_id = agent_id WHERE 0")

    # Adding the staging columns also locks the tables on PostgreSQL until commit.
    for name in _TABLES:
        op.add_column(name, sa.Column("new_agent_id", key_type))
    metadata = sa.MetaData()
    metadata.reflect(bind, only=_TABLES)

    if sqlite:
        # Defer the Agent/config FK cycle while Alembic rebuilds the tables.
        op.execute("PRAGMA defer_foreign_keys = ON")
        # Disconnecting can delete the highest connector ID. Keep it from being reused.
        connector_sequence = bind.scalar(
            sa.text("SELECT seq FROM sqlite_sequence WHERE name = 'connector'")
        )
    else:
        # Drop the Agent/config FK cycle before changing the PostgreSQL column types.
        constraints = [
            fk
            for name in _TABLES
            for fk in metadata.tables[name].foreign_key_constraints
            if "agent_id" in fk.column_keys
        ]
        for fk in constraints:
            bind.execute(sa.schema.DropConstraint(fk))
        if to_uuid:
            op.alter_column("agent", "agent_id", server_default=None)
            op.execute(
                sa.schema.DropSequence(
                    sa.Sequence("agent_agent_id_seq"), if_exists=True
                )
            )

    _backfill_agent_ids(metadata, key_type)

    for name in _TABLES:
        _replace_agent_id_column(metadata.tables[name], key_type, sqlite=sqlite)

    if sqlite:
        if connector_sequence is not None:
            bind.execute(
                sa.text(
                    "UPDATE sqlite_sequence SET seq = :seq WHERE name = 'connector'"
                ),
                {"seq": connector_sequence},
            )
        if violation := bind.execute(sa.text("PRAGMA foreign_key_check")).first():
            raise RuntimeError(
                f"Foreign key violation after Agent ID migration: {violation}"
            )
        op.execute("PRAGMA defer_foreign_keys = OFF")
    else:
        if not to_uuid:
            # Start the restored serial sequence above the reassigned integer IDs.
            op.execute("CREATE SEQUENCE agent_agent_id_seq OWNED BY agent.agent_id")
            op.execute(
                "SELECT setval('agent_agent_id_seq', "
                "COALESCE(MAX(agent_id), 0) + 1, false) FROM agent"
            )
            op.alter_column(
                "agent",
                "agent_id",
                server_default=sa.Sequence("agent_agent_id_seq").next_value(),
            )
        for fk in constraints:
            bind.execute(sa.schema.AddConstraint(fk))


def _backfill_agent_ids(
    metadata: sa.MetaData, key_type: sa.Uuid[UUID] | sa.BigInteger
) -> None:
    """Stage each new ID on its Agent, then copy it to every referencing row."""
    bind = op.get_bind()
    agent = metadata.tables["agent"]
    # Integer IDs retain list order on downgrade, including for archived Agents.
    old_ids = bind.scalars(
        sa.select(agent.c.agent_id).order_by(agent.c.created_at, agent.c.agent_id)
    )
    ids = [
        {
            "old_id": old_id,
            "new_id": uuid4() if isinstance(key_type, sa.Uuid) else index,
        }
        for index, old_id in enumerate(old_ids, start=1)
    ]
    if ids:
        bind.execute(
            agent.update()
            .where(agent.c.agent_id == sa.bindparam("old_id"))
            .values(new_agent_id=sa.bindparam("new_id", type_=key_type)),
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


def _replace_agent_id_column(
    table: sa.Table, key_type: sa.Uuid[UUID] | sa.BigInteger, *, sqlite: bool
) -> None:
    to_uuid = isinstance(key_type, sa.Uuid)
    sqlite_integer_pk = sqlite and table.name == "agent" and not to_uuid
    autoincrement = sqlite_integer_pk or table.name in ("space_item", "connector")
    copy_ids = (
        table.update()
        .where(table.c.new_agent_id.is_not(None))
        .values(agent_id=table.c.new_agent_id)
    )
    # On SQLite, write integers before the rebuild so it never casts UUIDs
    # to integers. Write UUIDs afterwards, once the old integer PK is gone.
    if sqlite and not to_uuid:
        op.execute(copy_ids)
    with op.batch_alter_table(
        table.name,
        copy_from=table,
        table_kwargs={"sqlite_autoincrement": autoincrement},
    ) as batch:
        batch.alter_column(
            "agent_id",
            type_=sa.Integer() if sqlite_integer_pk else key_type,
            postgresql_using="new_agent_id",
        )
    if sqlite and to_uuid:
        op.execute(copy_ids)
    op.drop_column(table.name, "new_agent_id")
