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
from string import ascii_letters, digits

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
    # Strip the slug characters to locate the end of the namespace prefix.
    space_id = sa.column("id", sa.String)
    id_chars = ascii_letters + digits + "_-"
    prefix = sa.func.rtrim(space_id, id_chars)
    prefix_len = sa.func.length(prefix)
    slug = sa.func.substr(space_id, prefix_len + 1)
    valid_id = sa.and_(
        sa.func.substr(space_id, 1, 1) == "@",
        prefix_len >= 3,
        sa.func.ltrim(sa.func.substr(prefix, 2), id_chars) == "/",
        (sa.func.length(space_id) - prefix_len).between(1, 40),
    )

    with _alter_space():
        with op.batch_alter_table("space") as batch:
            batch.create_check_constraint("ck_space_id_format", valid_id)
        # Fold ASCII I before lower() for PostgreSQL databases using Turkish rules.
        op.create_index(
            "uq_space_namespace_slug",
            "space",
            [prefix, sa.func.lower(sa.func.replace(slug, "I", "i"))],
            unique=True,
        )


def downgrade() -> None:
    """Remove the two constraints and keep the Space rows."""
    with _alter_space():
        op.drop_index("uq_space_namespace_slug", table_name="space")
        with op.batch_alter_table("space") as batch:
            batch.drop_constraint("ck_space_id_format", type_="check")
