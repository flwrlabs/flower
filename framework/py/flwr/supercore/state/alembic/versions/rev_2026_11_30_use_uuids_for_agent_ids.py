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
"""Use UUIDs for agent IDs.

Revision ID: 9c38efe5e28f
Revises: 28579cfada87
Create Date: 2026-11-30 16:48:08.732510
"""
from collections import defaultdict
from collections.abc import Sequence
from uuid import uuid4

import sqlalchemy as sa
from alembic import op

# pylint: disable=no-member

# revision identifiers, used by Alembic.
revision: str = "9c38efe5e28f"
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


_RESTORE_BACKUP = "Restore the pre-migration backup to recover numeric Agent IDs."


def upgrade() -> None:
    """Replace each legacy Agent identity everywhere it is persisted."""
    bind = op.get_bind()
    # Older revisions could delete Agents while retaining their event history.
    ids: dict[str, str] = defaultdict(lambda: str(uuid4()))
    for old_id in bind.scalars(sa.text("SELECT agent_id FROM agent")):
        ids[str(old_id)] = str(uuid4())

    _migrate_event_ids(ids)

    # A short-lived lookup serves all foreign keys and both file namespaces.
    mapping = op.create_table(
        "agent_id_map",
        sa.Column("old_id", sa.BigInteger(), primary_key=True, autoincrement=False),
        sa.Column("new_id", sa.String(36), nullable=False, unique=True),
        prefixes=["TEMPORARY"],
    )
    if ids:
        bind.execute(
            mapping.insert(),
            [{"old_id": int(old), "new_id": new} for old, new in ids.items()],
        )
    for table in ("file", "file_revision"):
        op.execute(
            f"UPDATE {table} SET scope = 'agent-' || agent_id_map.new_id "
            f"FROM agent_id_map WHERE {table}.scope = "
            "'agent-' || CAST(agent_id_map.old_id AS VARCHAR)"
        )
    if bind.dialect.name == "sqlite":
        _change_sqlite_columns(True)
    else:
        _change_postgresql_columns(True)
    op.drop_table("agent_id_map")


def downgrade() -> None:
    """Restore the numeric schema only when no UUID identities need reverting."""
    bind = op.get_bind()
    if bind.scalar(sa.text("SELECT 1 FROM agent LIMIT 1")):
        raise RuntimeError(_RESTORE_BACKUP)
    # Historical snapshots can outlive the last Agent row.
    _migrate_event_ids(None)
    if bind.dialect.name == "sqlite":
        _change_sqlite_columns(False)
    else:
        _change_postgresql_columns(False)


def _migrate_event_ids(ids: dict[str, str] | None) -> None:
    bind = op.get_bind()
    # Replay uses the original protobuf JSON snapshots, including legacy messages.
    events = sa.Table("events", sa.MetaData(), autoload_with=bind)
    kinds = (
        "agent.created",
        "agent.updated",
        "agent.deleted",
        "space.created",
        "item.created",
        "message.created",
        "run.created",
    )
    for event_id, kind, payload in bind.execute(
        sa.select(events.c.event_id, events.c.type, events.c.payload)
        .where(events.c.type.in_(kinds))
        .execution_options(yield_per=1000)
    ):
        if kind.startswith("agent."):
            identities, key = [payload], "id"
        elif kind == "space.created":
            identities, key = payload.get("participants", []), "agent_id"
        elif kind == "run.created":
            identities, key = [payload], "agent_id"
        else:
            identities, key = [payload.get("author", {})], "agent_id"
        references = [item for item in identities if key in item]
        if not references:
            continue
        if ids is None:
            raise RuntimeError(_RESTORE_BACKUP)
        for item in references:
            item[key] = ids[str(item[key])]
        bind.execute(
            events.update().where(events.c.event_id == event_id).values(payload=payload)
        )


def _change_sqlite_columns(upgrading: bool) -> None:
    bind = op.get_bind()
    # Defer the Agent/config cycle while Alembic recreates the tables.
    with bind.begin_nested():
        op.execute("PRAGMA defer_foreign_keys = ON")
        for table in _TABLES:
            numeric = sa.Integer() if table == "agent" else sa.BigInteger()
            auto = table in ("connector", "space_item") or (
                table == "agent" and not upgrading
            )
            seq = (
                bind.scalar(
                    sa.text("SELECT seq FROM sqlite_sequence WHERE name=:name"),
                    {"name": table},
                )
                if auto
                else None
            )
            with op.batch_alter_table(
                table, table_kwargs={"sqlite_autoincrement": auto}
            ) as batch:
                batch.alter_column(
                    "agent_id",
                    existing_type=numeric if upgrading else sa.Uuid(),
                    type_=sa.Uuid() if upgrading else numeric,
                )
            if upgrading:
                op.execute(
                    f"UPDATE {table} SET agent_id = (SELECT replace(new_id, '-', '') "
                    "FROM agent_id_map "
                    f"WHERE old_id = {table}.agent_id) WHERE agent_id IS NOT NULL"
                )
            # Preserve the AUTOINCREMENT high-water mark, including deleted rows.
            if seq is not None:
                bind.execute(
                    sa.text("UPDATE sqlite_sequence SET seq=:seq WHERE name=:name"),
                    {"seq": seq, "name": table},
                )
        # SQLite's deferred counter misses the rename performed by the batch rebuild.
        if violation := bind.execute(sa.text("PRAGMA foreign_key_check")).first():
            raise RuntimeError(
                f"Foreign key violation after Agent ID migration: {violation}"
            )
        op.execute("PRAGMA defer_foreign_keys = OFF")


def _change_postgresql_columns(upgrading: bool) -> None:
    bind = op.get_bind()
    # PostgreSQL requires removal of both sides of the Agent/config FK cycle.
    metadata = sa.MetaData()
    metadata.reflect(bind, only=_TABLES)
    constraints = [
        fk
        for name in _TABLES
        for fk in metadata.tables[name].foreign_key_constraints
        if "agent_id" in fk.column_keys
    ]
    for fk in constraints:
        bind.execute(sa.schema.DropConstraint(fk))

    # USING accepts a function call but cannot look up the mapping in a subquery.
    if upgrading:
        op.execute("ALTER TABLE agent ALTER COLUMN agent_id DROP DEFAULT")
        op.execute(
            "CREATE FUNCTION pg_temp.agent_uuid(bigint) RETURNS uuid "
            "LANGUAGE SQL STABLE STRICT AS "
            "'SELECT new_id::uuid FROM agent_id_map WHERE old_id = $1'"
        )
    for table in _TABLES:
        op.alter_column(
            table,
            "agent_id",
            type_=sa.Uuid() if upgrading else sa.BigInteger(),
            postgresql_using=(
                "pg_temp.agent_uuid(agent_id)" if upgrading else "NULL::bigint"
            ),
        )

    # Numeric IDs use a sequence on the old schema and application UUIDs on the new.
    if upgrading:
        op.execute("DROP FUNCTION pg_temp.agent_uuid(bigint)")
        op.execute("DROP SEQUENCE IF EXISTS agent_agent_id_seq")
    else:
        op.execute("CREATE SEQUENCE agent_agent_id_seq OWNED BY agent.agent_id")
        op.execute(
            "ALTER TABLE agent ALTER COLUMN agent_id SET DEFAULT "
            "nextval('agent_agent_id_seq')"
        )
    for fk in constraints:
        bind.execute(sa.schema.AddConstraint(fk))
