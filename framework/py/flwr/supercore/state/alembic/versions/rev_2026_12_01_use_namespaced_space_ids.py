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
Revises: ab0128c2c9e6
Create Date: 2026-12-01 22:30:39.370458
"""
from collections.abc import Sequence
from uuid import UUID, uuid4

import sqlalchemy as sa
from alembic import op

from flwr.common.constant import NOOP_ACCOUNT_NAME, NOOP_FLWR_AID
from flwr.supercore.utils import resolve_account_ids

# pylint: disable=no-member

revision: str = "220b7d39762e"
down_revision: str | Sequence[str] | None = "ab0128c2c9e6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Include denormalized task references. Historical event payloads are snapshots.
_SPACE_COLUMNS = {
    "agent": "default_space_id",
    "events": "space_id",
    "run": "space_id",
    "space_item": "space_id",
    "space_participant": "space_id",
    "task": "space_id",
    "space": "id",  # Widen the primary key last and restore its UUID type first.
}


def _owner_handles(owner_ids: set[str]) -> dict[str, str]:
    """Resolve retained handles without depending on a running federation manager."""
    handles = {NOOP_FLWR_AID: NOOP_ACCOUNT_NAME}
    if remaining := owner_ids - handles.keys():
        handles.update(resolve_account_ids(remaining))
        if missing := remaining - handles.keys():
            raise RuntimeError(f"Missing Space owner handles for {sorted(missing)}")
    return handles


def upgrade() -> None:
    """Assign namespaced IDs to Agent default Spaces."""
    _migrate(to_namespaced=True)


def downgrade() -> None:
    """Assign fresh UUIDs to Spaces and restore the previous schema."""
    _migrate(to_namespaced=False)


def _migrate(*, to_namespaced: bool) -> None:
    bind = op.get_bind()
    sqlite = bind.dialect.name == "sqlite"
    if sqlite:
        # Enclose SQLite DDL in the same write transaction as the backfill.
        op.execute("UPDATE space SET id = id WHERE 0")
        op.execute("PRAGMA defer_foreign_keys = ON")
    else:
        # Flush deferred Agent/config checks before subsequent ALTER TABLE calls.
        op.execute("SET CONSTRAINTS ALL IMMEDIATE")
        # Hold writes while the mapping is built and the Space FKs are replaced.
        op.execute(
            "LOCK TABLE " + ", ".join(_SPACE_COLUMNS) + " IN ACCESS EXCLUSIVE MODE"
        )

    if to_namespaced:
        _delete_orphaned_spaces()

    # Reflect the original FKs so each backend restores the same relationships.
    metadata = sa.MetaData()
    metadata.reflect(bind, only=list(_SPACE_COLUMNS))
    fk_names: dict[str, str] = {}
    for name, column in _SPACE_COLUMNS.items():
        table = metadata.tables[name]
        with op.batch_alter_table(
            name,
            copy_from=table,
            table_kwargs={"sqlite_autoincrement": name == "space_item"},
        ) as batch:
            for fk in table.c[column].foreign_keys:
                # Alembic needs a name to address even an anonymous SQLite FK.
                constraint = fk.constraint
                assert constraint is not None
                fk_names[name] = str(constraint.name or f"fk_{name}_{column}")
                constraint.name = fk_names[name]
                batch.drop_constraint(fk_names[name], type_="foreignkey")
            if to_namespaced:
                batch.alter_column(
                    column, type_=sa.String(), postgresql_using=f"{column}::text"
                )

    _rewrite_ids(to_namespaced=to_namespaced)

    # All IDs now match. Restore the parent type before reattaching its children.
    for name, column in reversed(_SPACE_COLUMNS.items()):
        with op.batch_alter_table(
            name, table_kwargs={"sqlite_autoincrement": name == "space_item"}
        ) as batch:
            if not to_namespaced:
                batch.alter_column(
                    column, type_=sa.Uuid(), postgresql_using=f"{column}::uuid"
                )
            if name in fk_names:
                batch.create_foreign_key(fk_names[name], "space", [column], ["id"])

    if sqlite:
        # Rebuilding referenced tables can leave SQLite's deferred counter stale.
        if violation := bind.execute(sa.text("PRAGMA foreign_key_check")).first():
            raise RuntimeError(
                f"Foreign key violation after migrating Spaces: {violation}"
            )
        op.execute("PRAGMA defer_foreign_keys = OFF")


def _delete_orphaned_spaces() -> None:
    """Delete legacy Spaces outside the Agent default Space mapping."""
    orphan_spaces = (
        "SELECT id FROM space WHERE id NOT IN (SELECT default_space_id FROM agent)"
    )
    if op.get_bind().scalar(sa.text(f"{orphan_spaces} LIMIT 1")) is None:
        return
    space_filter = f"space_id IN ({orphan_spaces})"
    # A denormalized Task can still identify its Run after an earlier Run deletion.
    runs = (
        f"SELECT run_id FROM run WHERE {space_filter} AND run_id IS NOT NULL UNION "
        f"SELECT run_id FROM task WHERE {space_filter} AND NOT EXISTS "
        "(SELECT 1 FROM run WHERE run.run_id = task.run_id)"
    )
    run_filter = f"run_id IN ({runs})"
    tasks = f"SELECT task_id FROM task WHERE {run_filter}"

    # Tasks copy their Space from the Run. Remove dependents before either parent.
    op.execute(f"DELETE FROM task_logs WHERE task_id IN ({tasks})")
    for table in ("task_event", "task_usage"):
        op.execute(f"DELETE FROM {table} WHERE task_id IN ({tasks}) OR {run_filter}")
    op.execute(
        f"DELETE FROM task_message WHERE {run_filter} "
        f"OR src_task_id IN ({tasks}) OR dst_task_id IN ({tasks})"
    )

    # Release reply links before deleting messages with a restrictive self-FK.
    op.execute(
        "UPDATE message SET reply_to_message_id = NULL WHERE reply_to_message_id IN "
        f"(SELECT message_id FROM message WHERE {run_filter})"
    )
    # SQLite can run migrations with FK cascades disabled.
    for table in ("object_push_session_pending", "object_push_session_roots"):
        op.execute(
            f"DELETE FROM {table} WHERE session_id IN "
            f"(SELECT session_id FROM object_push_sessions WHERE {run_filter})"
        )
    # Each Run registers every object in its tree. Keep objects used by other Runs
    # and subtract deleted parents from their children's reference counts.
    objects = (
        f"SELECT object_id FROM run_objects WHERE {run_filter} EXCEPT "
        f"SELECT object_id FROM run_objects WHERE run_id NOT IN ({runs})"
    )
    removed_parents = f"parent_id IN ({objects})"
    op.execute(
        "UPDATE objects SET ref_count = ref_count - removed.parent_count FROM "
        "(SELECT child_id, COUNT(*) AS parent_count FROM object_children "
        f"WHERE {removed_parents} GROUP BY child_id) AS removed "
        "WHERE objects.object_id = removed.child_id"
    )
    op.execute(f"DELETE FROM object_children WHERE {removed_parents}")
    op.execute(f"DELETE FROM objects WHERE object_id IN ({objects})")

    # Delete denormalized Run membership before removing the Tasks that identify it.
    for table in (
        "message",
        "object_push_sessions",
        "run_objects",
        "run_connector",
        "series_runs",
    ):
        op.execute(f"DELETE FROM {table} WHERE {run_filter}")
    op.execute(f"DELETE FROM task WHERE {run_filter}")
    op.execute(f"DELETE FROM run WHERE {space_filter}")

    # A retained Run can reference a removed item independently of its own Space.
    op.execute(
        "UPDATE run SET trigger_item_id = NULL WHERE trigger_item_id IN "
        f"(SELECT id FROM space_item WHERE {space_filter})"
    )
    # Remove event deliveries first and preserve each user's feed sequence head.
    op.execute(
        "DELETE FROM user_events WHERE event_id IN "
        f"(SELECT event_id FROM events WHERE {space_filter})"
    )
    for table in ("events", "space_participant", "space_item"):
        op.execute(f"DELETE FROM {table} WHERE {space_filter}")
    op.execute(f"DELETE FROM space WHERE id IN ({orphan_spaces})")


def _rewrite_ids(*, to_namespaced: bool) -> None:
    """Use one mapping for the primary key and every stored reference."""
    bind = op.get_bind()
    if to_namespaced:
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
    op.bulk_insert(mapping, ids)
    if to_namespaced and sa.inspect(bind).has_table("federations"):
        collision = bind.scalar(
            sa.text(
                "SELECT new FROM _space_id_map JOIN federations ON new = id LIMIT 1"
            )
        )
        if collision:
            raise RuntimeError(f"Space ID already used by a federation: {collision}")

    for table, column in _SPACE_COLUMNS.items():
        op.execute(
            f"UPDATE {table} SET {column} = (SELECT new FROM _space_id_map "
            f"WHERE old = {table}.{column}) WHERE {column} IS NOT NULL"
        )
    op.drop_table("_space_id_map")
