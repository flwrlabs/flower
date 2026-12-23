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
"""Backfill run and task Space IDs.

Revision ID: 7a11a542b84c
Revises: 054f684b52d1
Create Date: 2026-12-18 09:32:45.211055
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# pylint: disable=no-member

# revision identifiers, used by Alembic.
revision: str = "7a11a542b84c"
down_revision: str | Sequence[str] | None = "054f684b52d1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Assign existing runs and their tasks to their owning Space."""
    conn = op.get_bind()
    # Flower 1.25 stored the OSS default without a namespace. Normalize it
    # before checking whether the default Space needs to be created.
    op.execute(
        "UPDATE run SET federation_id = '@none/default' "
        "WHERE federation_id = 'default' AND flwr_aid = '<id:none>' "
        "AND space_id IS NULL"
    )

    # Older OSS databases predate startup provisioning. Only seed a parent
    # when a no-op account actually submitted a Run in the default Space.
    if conn.scalar(
        sa.text(
            """
                SELECT EXISTS (
                    SELECT 1 FROM run WHERE federation_id = '@none/default'
                    AND flwr_aid = '<id:none>' AND space_id IS NULL
                ) AND NOT EXISTS (SELECT 1 FROM space WHERE id = '@none/default')
            """
        )
    ):
        op.execute(
            "INSERT INTO space (id, title, created_at) "
            "VALUES ('@none/default', '', CURRENT_TIMESTAMP)"
        )
        op.execute(
            "INSERT INTO space_participant (space_id, flwr_aid) "
            "VALUES ('@none/default', '<id:none>')"
        )

    # Extension migrations must provision their Spaces first. Never invent
    # membership or silently move a Run or task across Space boundaries.
    if conn.scalar(
        sa.text(
            """
                SELECT EXISTS (
                    SELECT 1 FROM run r LEFT JOIN space s
                      ON s.id = COALESCE(r.space_id, r.federation_id)
                    WHERE s.id IS NULL OR r.space_id <> r.federation_id
                )
            """
        )
    ):
        raise RuntimeError(
            "Missing or conflicting Run Space. Migrate federation Spaces first."
        )
    if conn.scalar(
        sa.text(
            """
                SELECT EXISTS (
                    SELECT 1 FROM task t JOIN run r ON r.run_id = t.run_id
                    WHERE t.space_id <> COALESCE(r.space_id, r.federation_id)
                )
            """
        )
    ):
        raise RuntimeError("Task Space conflicts with its Run")

    # Preserve existing Space runs and usage markers, including pending retries.
    op.execute("UPDATE run SET space_id = federation_id WHERE space_id IS NULL")
    op.execute(
        """
            UPDATE task SET space_id =
                (SELECT space_id FROM run WHERE run.run_id = task.run_id)
            WHERE space_id IS NULL
        """
    )


def downgrade() -> None:
    """Retain Space IDs because new Runs have no other ownership record."""
