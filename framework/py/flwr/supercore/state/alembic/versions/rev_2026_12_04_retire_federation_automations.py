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
"""Retire federation automations.

Revision ID: 6f124ac8e2d9
Revises: 220b7d39762e
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# pylint: disable=no-member

revision: str = "6f124ac8e2d9"
down_revision: str | Sequence[str] | None = "220b7d39762e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Stop active federation schedules while preserving their history."""
    # Federation automations no longer dispatch; stop them before the new code runs.
    op.execute(
        sa.text(
            "UPDATE automation SET status = 'stopped', "
            "stopped_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP "
            "WHERE agent_id IS NULL AND status = 'active'"
        )
    )


def downgrade() -> None:
    """Keep retired schedules stopped because resuming them is unsafe."""
