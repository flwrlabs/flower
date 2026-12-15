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
"""Unit tests for Space connector tool schemas and aliases."""

import re
from unittest.mock import Mock

import pytest

from flwr.supercore.typing import JSONObject

from .space_session import (
    _shared_tool_name,
    _SharedConnectorTool,
    _SpaceAgentConnectors,
    _tool_signature,
)


def test_model_tool_adds_the_required_account_selector() -> None:
    """Use the connection display names and preserve the native arguments."""
    group = _SharedConnectorTool(
        tool={
            "description": "List issues.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {"repo": {"type": "string"}},
                "required": ["repo"],
                "additionalProperties": False,
            },
        },
        connections={42: "GitHub · work", 73: "GitHub · personal"},
    )

    assert group.model_tool("github__list_issues") == {
        "type": "function",
        "name": "github__list_issues",
        "description": "List issues.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "repo": {"type": "string"},
                "connector_id": {
                    "type": "string",
                    "enum": ["42", "73"],
                    "description": "- 42: GitHub · work\n- 73: GitHub · personal",
                },
            },
            "required": ["connector_id", "repo"],
            "additionalProperties": False,
        },
    }


def test_tool_signature_matches_equivalent_schemas() -> None:
    """Ignore JSON object key order when comparing tool parameters."""
    first = _tool_signature({"parameters": {"type": "object", "properties": {}}})
    second = _tool_signature({"parameters": {"properties": {}, "type": "object"}})

    assert first is not None
    assert first == second


@pytest.mark.parametrize(
    "parameters",
    [
        {"type": "array"},
        {"type": "object", "properties": {"connector_id": {"type": "integer"}}},
        {"type": "object", "required": ["connector_id"]},
    ],
)
def test_tool_signature_rejects_incompatible_parameters(parameters: JSONObject) -> None:
    """Require an object schema with room for the account selector."""
    assert _tool_signature({"parameters": parameters}) is None


def test_tool_groups_keep_each_schema_with_its_own_accounts() -> None:
    """Group matching schemas and retain account membership for variants."""
    runtime = Mock()
    connectors = _SpaceAgentConnectors(runtime, Mock())
    connections: list[JSONObject] = [
        {"connector_id": 42, "connector_ref": "github", "display_name": "Work"},
        {"connector_id": 73, "connector_ref": "github", "display_name": "Personal"},
        {"connector_id": 99, "connector_ref": "github", "display_name": "Other"},
    ]
    tool = {"name": "github_search", "parameters": {"type": "object"}}
    variant = {**tool, "parameters": {"type": "object", "additionalProperties": False}}
    runtime.get_connector_tools.side_effect = [[tool], [tool], [variant]]

    # pylint: disable-next=protected-access
    groups = connectors._tool_groups("github", connections, refresh=False)

    assert [group.connections for group in groups["github_search"].values()] == [
        {42: "Work", 73: "Personal"},
        {99: "Other"},
    ]


@pytest.mark.parametrize(
    ("tool_name", "variant", "other_name", "other_variant"),
    [
        ("github_" + "a" * 70 + "x", None, "github_" + "a" * 70 + "y", None),
        ("github_issue.search", None, "github_issue_search", None),
        ("github_search", "schema-1", "github_search", "schema-2"),
    ],
)
def test_shared_tool_name_keeps_aliases_valid_and_distinct(
    tool_name: str, variant: str | None, other_name: str, other_variant: str | None
) -> None:
    """Keep truncated names, sanitized names, and schema variants distinct."""
    alias = _shared_tool_name("github", tool_name, variant)
    other = _shared_tool_name("github", other_name, other_variant)

    assert re.fullmatch(r"github__[a-zA-Z0-9_-]{1,56}", alias)
    assert re.fullmatch(r"github__[a-zA-Z0-9_-]{1,56}", other)
    assert alias != other
