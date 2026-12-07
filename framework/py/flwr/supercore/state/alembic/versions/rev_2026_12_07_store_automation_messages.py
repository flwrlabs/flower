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
"""Store automation messages and remove federation schedules.

Revision ID: b5cdfd42938a
Revises: 6f124ac8e2d9
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from flwr.proto.control_pb2 import StartRunRequest  # pylint: disable=E0611

# pylint: disable=no-member

revision: str = "b5cdfd42938a"
down_revision: str | Sequence[str] | None = "6f124ac8e2d9"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Keep agent schedules and remove retired federation history."""
    connection = op.get_bind()
    rows = connection.execute(
        sa.text(
            "SELECT automation_id, start_run_request FROM automation "
            "WHERE agent_id IS NOT NULL"
        )
    ).all()
    # Validate every surviving prompt before deleting rows or columns.
    messages = []
    for automation_id, payload in rows:
        message = StartRunRequest.FromString(payload or b"").user_prompt
        if not message.strip():
            raise ValueError(f"Automation {automation_id} has no message")
        messages.append((automation_id, message))

    connection.execute(sa.text("DELETE FROM automation WHERE agent_id IS NULL"))
    with op.batch_alter_table("automation", schema=None) as batch_op:
        batch_op.add_column(sa.Column("message", sa.String(), nullable=True))
    for automation_id, message in messages:
        connection.execute(
            sa.text(
                "UPDATE automation SET message = :message WHERE automation_id = :id"
            ),
            {"id": automation_id, "message": message},
        )
    with op.batch_alter_table("automation", schema=None) as batch_op:
        batch_op.alter_column("message", existing_type=sa.String(), nullable=False)
        batch_op.alter_column(
            "agent_id", existing_type=sa.CHAR(length=32), nullable=False
        )
        batch_op.drop_index("idx_automation_federation_id_status_updated_at")
        batch_op.drop_column("federation_id")
        batch_op.drop_column("series_id")
        batch_op.drop_column("start_run_request")


def downgrade() -> None:
    """Restore the old schema without recreating deleted federation schedules."""
    connection = op.get_bind()
    messages = connection.execute(
        sa.text("SELECT automation_id, message FROM automation")
    ).all()
    with op.batch_alter_table("automation", schema=None) as batch_op:
        batch_op.add_column(
            sa.Column("start_run_request", sa.LargeBinary(), nullable=True)
        )
        batch_op.add_column(sa.Column("series_id", sa.BigInteger(), nullable=True))
        batch_op.add_column(sa.Column("federation_id", sa.String(), nullable=True))
    for automation_id, message in messages:
        connection.execute(
            sa.text(
                "UPDATE automation SET start_run_request = :request "
                "WHERE automation_id = :id"
            ),
            {
                "id": automation_id,
                "request": StartRunRequest(user_prompt=message).SerializeToString(),
            },
        )
    with op.batch_alter_table("automation", schema=None) as batch_op:
        batch_op.create_index(
            "idx_automation_federation_id_status_updated_at",
            ["federation_id", "status", "updated_at"],
        )
        batch_op.alter_column(
            "agent_id", existing_type=sa.CHAR(length=32), nullable=True
        )
        batch_op.drop_column("message")
