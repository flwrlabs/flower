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
"""Add Federation fields to Space.

Revision ID: 4b30674beb32
Revises: 220b7d39762e
Create Date: 2026-12-04 11:38:57.176604
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from flwr.supercore.state.schema.types import UTCDateTime

# pylint: disable=no-member

# revision identifiers, used by Alembic.
revision: str = "4b30674beb32"
down_revision: str | Sequence[str] | None = "220b7d39762e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    if op.get_bind().dialect.name == "sqlite":
        # Start a write transaction so interrupted column additions roll back together.
        op.execute("UPDATE space SET title = title WHERE 0")
    # Alter the referenced Space table in place on SQLite.
    with op.batch_alter_table("space", recreate="never") as batch_op:
        batch_op.add_column(sa.Column("description", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("icon_key", sa.String(), nullable=True))
        batch_op.add_column(sa.Column("archived_at", UTCDateTime(), nullable=True))
        batch_op.add_column(
            sa.Column(
                "simulation",
                sa.Boolean(),
                server_default=sa.text("false"),
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column(
                "can_invite_members",
                sa.Boolean(),
                server_default=sa.text("false"),
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column(
                "can_add_supernodes",
                sa.Boolean(),
                server_default=sa.text("false"),
                nullable=False,
            )
        )
        batch_op.add_column(
            sa.Column(
                "can_archive",
                sa.Boolean(),
                server_default=sa.text("false"),
                nullable=False,
            )
        )


def downgrade() -> None:
    """Downgrade schema."""
    if op.get_bind().dialect.name == "sqlite":
        # Keep all column removals in the same SQLite write transaction.
        op.execute("UPDATE space SET title = title WHERE 0")
    # Drop only the added columns so existing Space references stay valid.
    with op.batch_alter_table("space", recreate="never") as batch_op:
        batch_op.drop_column("can_archive")
        batch_op.drop_column("can_add_supernodes")
        batch_op.drop_column("can_invite_members")
        batch_op.drop_column("simulation")
        batch_op.drop_column("archived_at")
        batch_op.drop_column("icon_key")
        batch_op.drop_column("description")
