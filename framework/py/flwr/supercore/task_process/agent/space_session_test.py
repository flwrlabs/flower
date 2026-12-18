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
                    "description": "42: GitHub · work; 73: GitHub · personal",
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


def test_tool_groups_omit_actions_with_conflicting_schemas() -> None:
    """Keep matching tools available when another action has conflicting schemas."""
    runtime = Mock()
    connectors = _SpaceAgentConnectors(runtime, Mock())
    connections: list[JSONObject] = [
        {"connector_id": 42, "connector_ref": "github", "display_name": "Work"},
        {"connector_id": 73, "connector_ref": "github", "display_name": "Personal"},
        {"connector_id": 99, "connector_ref": "github", "display_name": "Other"},
    ]
    search = {"name": "github_search", "parameters": {"type": "object"}}
    variant = {
        **search,
        "parameters": {"type": "object", "additionalProperties": False},
    }
    list_issues = {**search, "name": "github_list_issues"}
    runtime.get_connector_tools.side_effect = [
        [search, list_issues],
        [variant, list_issues],
        [search],
    ]

    # pylint: disable-next=protected-access
    groups = connectors._tool_groups("github", connections, refresh=False)

    assert set(groups) == {"github_list_issues"}
    assert groups["github_list_issues"].connections == {42: "Work", 73: "Personal"}


@pytest.mark.parametrize(
    ("tool_name", "expected"),
    [
        ("github_search", "github__search"),
        ("github_issue-search", "github__issue-search"),
        ("github_" + "a" * 56, "github__" + "a" * 56),
        ("github_" + "a" * 57, None),
        ("github_issue.search", None),
    ],
)
def test_shared_tool_name_validates_stable_alias(
    tool_name: str, expected: str | None
) -> None:
    """Use a stable provider prefix and reject unsupported function names."""
    assert _shared_tool_name("github", tool_name) == expected
