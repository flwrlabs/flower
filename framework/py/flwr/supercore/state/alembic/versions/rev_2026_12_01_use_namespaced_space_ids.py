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
"""Use namespaced Space IDs.

Revision ID: 220b7d39762e
Revises: a274981eb53f
Create Date: 2026-12-01 22:30:39.370458
"""
from collections.abc import Sequence
from uuid import UUID, uuid4

import sqlalchemy as sa
from alembic import op

from flwr.common.constant import NOOP_ACCOUNT_NAME, NOOP_FLWR_AID

# pylint: disable=no-member

revision: str = "220b7d39762e"
down_revision: str | Sequence[str] | None = "a274981eb53f"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Include denormalized task references. Historical event payloads are snapshots.
_SPACE_COLUMNS = {
    "space": "id",
    "agent": "default_space_id",
    "events": "space_id",
    "run": "space_id",
    "space_item": "space_id",
    "space_participant": "space_id",
    "task": "space_id",
}


def _owner_handles(owner_ids: set[str]) -> dict[str, str]:
    """Resolve retained handles without depending on a running federation manager."""
    handles = {NOOP_FLWR_AID: NOOP_ACCOUNT_NAME}
    if remaining := owner_ids - handles.keys():
        from flwr.ee.postgres.database import get_platform_api_db
        from flwr.sgxt.account import AccountResolver

        resolver = AccountResolver.from_database_url_factory(get_platform_api_db)
        handles.update(resolver.resolve_ids(remaining))
        if missing := remaining - handles.keys():
            raise RuntimeError(f"Missing Space owner handles for {sorted(missing)}")
    return handles


def upgrade() -> None:
    """Migrate Agent default Spaces and discard unused experimental Spaces."""
    _migrate(to_namespaced=True)


def downgrade() -> None:
    """Assign fresh UUIDs to surviving Spaces and restore the previous schema."""
    _migrate(to_namespaced=False)


def _migrate(*, to_namespaced: bool) -> None:
    bind = op.get_bind()
    sqlite = bind.dialect.name == "sqlite"
    if sqlite:
        # Enclose SQLite DDL in the same write transaction as the backfill.
        op.execute("UPDATE space SET id = id WHERE 0")
        op.execute("PRAGMA defer_foreign_keys = ON")
        item_sequence = bind.scalar(
            sa.text("SELECT seq FROM sqlite_sequence WHERE name = 'space_item'")
        )
    else:
        # Flush deferred Agent/config checks before subsequent ALTER TABLE calls.
        op.execute("SET CONSTRAINTS ALL IMMEDIATE")
        # Hold writes while the mapping is built and the Space FKs are replaced.
        op.execute(
            "LOCK TABLE " + ", ".join(_SPACE_COLUMNS) + " IN ACCESS EXCLUSIVE MODE"
        )

    if to_namespaced:
        _discard_nondefault_spaces()
        agents = bind.execute(
            sa.text("SELECT default_space_id, flwr_aid, agent_id FROM agent")
        ).all()
        handles = _owner_handles({owner for _, owner, _ in agents})
        ids = [
            {"old": str(old), "new": f"@{handles[owner]}/{UUID(str(agent))}"}
            for old, owner, agent in agents
        ]
    else:
        ids = [
            {"old": old, "new": uuid4().hex}
            for old in bind.scalars(sa.text("SELECT id FROM space"))
        ]

    # The primary key also rejects a default Space shared by two Agents.
    mapping = op.create_table(
        "_space_id_map",
        sa.Column("old", sa.String(), primary_key=True),
        sa.Column("new", sa.String(), nullable=False, unique=True),
        prefixes=["TEMPORARY"],
    )
    if ids:
        bind.execute(mapping.insert(), ids)
    if to_namespaced and sa.inspect(bind).has_table("federations"):
        collision = bind.scalar(
            sa.text(
                "SELECT new FROM _space_id_map JOIN federations ON new = id LIMIT 1"
            )
        )
        if collision:
            raise RuntimeError(f"Space ID already used by a federation: {collision}")

    # PostgreSQL requires referencing columns and the referenced key to agree.
    foreign_keys = []
    if not sqlite:
        for table in _SPACE_COLUMNS:
            for fk in sa.inspect(bind).get_foreign_keys(table):
                if fk["referred_table"] == "space":
                    # PostgreSQL assigns names even to implicitly declared FKs.
                    assert fk["name"] is not None
                    foreign_keys.append((table, fk))
                    op.drop_constraint(fk["name"], table, type_="foreignkey")

    for table, column in _SPACE_COLUMNS.items():
        # Rewrite strings before restoring UUIDs, or after widening UUIDs to strings.
        update = (
            f"UPDATE {table} SET {column} = (SELECT new FROM _space_id_map "
            f"WHERE old = {table}.{column}) WHERE {column} IS NOT NULL"
        )
        if not to_namespaced:
            op.execute(update)
        with op.batch_alter_table(
            table, table_kwargs={"sqlite_autoincrement": table == "space_item"}
        ) as batch:
            batch.alter_column(
                column,
                type_=sa.String() if to_namespaced else sa.Uuid(),
                postgresql_using=(
                    f"{column}::text" if to_namespaced else f"{column}::uuid"
                ),
            )
        if to_namespaced:
            op.execute(update)
    op.drop_table("_space_id_map")

    if sqlite:
        # Rebuilding space_item must preserve its cursor high-water mark.
        if item_sequence is not None:
            bind.execute(
                sa.text(
                    "UPDATE sqlite_sequence SET seq = :seq WHERE name = 'space_item'"
                ),
                {"seq": item_sequence},
            )
        if violation := bind.execute(sa.text("PRAGMA foreign_key_check")).first():
            raise RuntimeError(
                f"Foreign key violation after migrating Spaces: {violation}"
            )
        op.execute("PRAGMA defer_foreign_keys = OFF")
    else:
        for table, fk in foreign_keys:
            op.create_foreign_key(
                fk["name"], table, "space", fk["constrained_columns"], ["id"]
            )


def _discard_nondefault_spaces() -> None:
    """Keep run history intact and remove deliveries for discarded conversations."""
    bind = op.get_bind()
    orphan = "NOT IN (SELECT default_space_id FROM agent)"
    for table in ("run", "task"):
        if space := bind.scalar(
            sa.text(f"SELECT space_id FROM {table} WHERE space_id {orphan} LIMIT 1")
        ):
            raise RuntimeError(f"Non-default Space {space} is referenced by {table}")
    op.execute(
        "DELETE FROM user_events WHERE event_id IN "
        f"(SELECT event_id FROM events WHERE space_id {orphan})"
    )
    for table in ("events", "space_participant", "space_item"):
        op.execute(f"DELETE FROM {table} WHERE space_id {orphan}")
    op.execute(f"DELETE FROM space WHERE id {orphan}")
