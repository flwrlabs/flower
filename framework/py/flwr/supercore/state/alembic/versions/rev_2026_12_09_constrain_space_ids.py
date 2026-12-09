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
"""Constrain Space IDs.

Revision ID: 054f684b52d1
Revises: 4b30674beb32
Create Date: 2026-12-09 15:58:31.735735
"""
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import sqlalchemy as sa
from alembic import op

# pylint: disable=no-member

# revision identifiers, used by Alembic.
revision: str = "054f684b52d1"
down_revision: str | Sequence[str] | None = "4b30674beb32"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


@contextmanager
def _alter_space() -> Iterator[None]:
    """Keep references valid across SQLite's transactional rebuild of Space."""
    conn = op.get_bind()
    if conn.dialect.name != "sqlite":
        yield
        return

    # Start a write transaction before any SQLite DDL so a conflict rolls back
    # both constraints. Defer enabled FKs while Alembic replaces the parent.
    op.execute("UPDATE space SET id = id WHERE 0")
    defer = conn.scalar(sa.text("PRAGMA foreign_keys")) and not conn.scalar(
        sa.text("PRAGMA defer_foreign_keys")
    )
    if defer:
        op.execute("PRAGMA defer_foreign_keys = ON")
    yield
    if defer:
        if conn.execute(sa.text("PRAGMA foreign_key_check")).first():
            raise RuntimeError("Foreign key violation after rebuilding space")
        op.execute("PRAGMA defer_foreign_keys = OFF")


def upgrade() -> None:
    """Validate existing IDs and enforce uniqueness without changing their spelling."""
    if op.get_context().dialect.name == "sqlite":
        namespace = "substr(id, 1, instr(id, '/') - 1)"
        slug = "substr(id, instr(id, '/') + 1)"
        valid_id = f"""id GLOB '@?*/*' AND instr(id, char(0)) = 0
            AND substr(id, 2, instr(id, '/') - 2) NOT GLOB '*[^A-Za-z0-9_-]*'
            AND length({slug}) BETWEEN 1 AND 40
            AND {slug} NOT GLOB '*[^A-Za-z0-9_-]*'"""
    else:
        namespace = """split_part(id::text COLLATE "C", '/', 1)"""
        slug = """split_part(id::text COLLATE "C", '/', 2)"""
        valid_id = r"""id COLLATE "C" ~ '\A@[A-Za-z0-9_-]+/[A-Za-z0-9_-]{1,40}\Z'"""

    with _alter_space():
        with op.batch_alter_table("space") as batch:
            batch.create_check_constraint("ck_space_id_format", valid_id)
        op.create_index(
            "uq_space_namespace_slug",
            "space",
            [sa.text(namespace), sa.text(f"lower({slug})")],
            unique=True,
        )


def downgrade() -> None:
    """Remove the two constraints and keep the Space rows."""
    with _alter_space():
        op.drop_index("uq_space_namespace_slug", table_name="space")
        with op.batch_alter_table("space") as batch:
            batch.drop_constraint("ck_space_id_format", type_="check")
