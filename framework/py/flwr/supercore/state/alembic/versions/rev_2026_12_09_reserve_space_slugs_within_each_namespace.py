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
"""Reserve Space slugs within each namespace.

Revision ID: 054f684b52d1
Revises: 4b30674beb32
Create Date: 2026-12-09 15:37:13.580032
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# pylint: disable=no-member

# revision identifiers, used by Alembic.
revision: str = "054f684b52d1"
down_revision: str | Sequence[str] | None = "4b30674beb32"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Reserve every slug in its exact namespace, including archived Spaces."""
    # SQLite autogenerate skips expression indexes. Build the index directly so
    # collisions abort the upgrade without rewriting IDs or their references.
    if op.get_context().dialect.name == "sqlite":
        key = "substr(id, 1, instr(id, '/')) || lower(substr(id, instr(id, '/') + 1))"
    else:
        key = """((split_part(id::text COLLATE "C", '/', 1) || '/') ||
                  lower(split_part(id::text COLLATE "C", '/', 2)))"""
    op.create_index("uq_space_namespace_slug", "space", [sa.text(key)], unique=True)


def downgrade() -> None:
    """Release the slug reservation while keeping the stored IDs."""
    op.drop_index("uq_space_namespace_slug", table_name="space")
