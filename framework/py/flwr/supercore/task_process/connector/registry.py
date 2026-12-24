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
"""Connector registry indexed by connector reference and tool name."""

from copy import deepcopy
from dataclasses import replace

from flwr.supercore.task_process.usage import TaskUsageRecorder
from flwr.supercore.typing import JSONObject, JSONValue

from . import browser_use, filesystem, web_fetch, web_search
from .automation import START_AUTOMATION_TOOL_NAME, make_start_automation_tool
from .definition import (
    ActionDefinition,
    ConnectorContext,
    ConnectorDefinition,
    ConnectorExecutionContext,
)
from .loader import load_oauth_connectors
from .oauth import OAuthFlow

_DISCOVERY_TOOL_SUFFIX = "__discover_tools"

CONNECTORS = (
    web_search.CONNECTOR,
    web_fetch.CONNECTOR,
    browser_use.CONNECTOR,
    filesystem.CONNECTOR,
    *load_oauth_connectors(),
)
_CONNECTORS_BY_REF = {connector.ref: connector for connector in CONNECTORS}
_CONNECTORS_BY_TOOL = {
    name: connector for connector in CONNECTORS for name in connector.executors
}

OAUTH_FLOWS: dict[str, OAuthFlow] = {
    connector.ref: connector.oauth_flow
    for connector in CONNECTORS
    if connector.oauth_flow is not None
}


def invoke_connector(
    tool_name: str,
    arguments: JSONObject,
    usage_recorder: TaskUsageRecorder,
    credentials: JSONObject | None = None,
    config: JSONObject | None = None,
) -> JSONValue:
    """Invoke one connector tool by its model-facing name."""
    connector = _resolve_connector(tool_name)
    if connector is None:
        raise ValueError(f"Unsupported connector '{tool_name}'.")
    if connector.requires_credentials and (credentials is None or config is None):
        raise RuntimeError("Connector credentials are required.")
    context = ConnectorExecutionContext(
        credentials=credentials or {},
        config=config or {},
        usage_recorder=usage_recorder,
    )
    if executor := connector.executors.get(tool_name):
        return executor(arguments, context)
    if connector.tool_source is not None:
        if is_connector_discovery_tool(tool_name):
            return [
                action.tool(connector.ref)
                for action in connector.tool_source.discover(context)
            ]
        if action := get_connector_action_name(tool_name, connector.ref):
            return connector.tool_source.execute(
                arguments, replace(context, action_name=action)
            )
    raise ValueError(f"Unsupported connector '{tool_name}'.")


def requires_connector_credentials(tool_name: str) -> bool:
    """Return whether a tool's connector uses federation-scoped credentials."""
    connector = _resolve_connector(tool_name)
    return connector is not None and connector.requires_credentials


def get_connector_ref(tool_name: str) -> str:
    """Resolve a connector tool name to its connector reference."""
    connector = _resolve_connector(tool_name)
    return connector.ref if connector is not None else tool_name


def get_connector_action_name(tool_name: str, connector_ref: str) -> str | None:
    """Return the exact provider action used for both grant lookup and execution."""
    prefix = f"{connector_ref}_"
    if tool_name.startswith(prefix):
        return tool_name[len(prefix) :] or None
    return None


def get_connector_tools(connector_ref: str) -> list[JSONObject]:
    """Return model-facing tools for a connector or agent-handled automation."""
    if connector_ref == START_AUTOMATION_TOOL_NAME:
        return [make_start_automation_tool()]
    connector = _CONNECTORS_BY_REF.get(connector_ref)
    if connector is None:
        raise ValueError(f"Unsupported connector '{connector_ref}'.")
    return list(deepcopy(connector.tools))


def discover_connector_actions(
    connector_ref: str, credentials: JSONObject, config: JSONObject
) -> list[ActionDefinition]:
    """Discover normalized actions without launching a connector task."""
    connector = _CONNECTORS_BY_REF.get(connector_ref)
    if (
        connector is None
        or not connector.requires_credentials
        or not connector.tool_source
    ):
        raise ValueError(f"Unsupported dynamic connector '{connector_ref}'.")
    context = ConnectorContext(
        credentials=credentials,
        config=config,
    )
    return list(connector.tool_source.discover(context))


def get_connector_discovery_tool(connector_ref: str) -> str | None:
    """Return the credential-bound operation for discovering a connector's actions."""
    connector = _CONNECTORS_BY_REF.get(connector_ref)
    if connector is not None and connector.tool_source is not None:
        return f"{connector_ref}{_DISCOVERY_TOOL_SUFFIX}"
    return None


def is_connector_discovery_tool(tool_name: str) -> bool:
    """Return whether a tool is a dynamic connector's discovery operation."""
    if (connector := _resolve_connector(tool_name)) is None:
        return False
    return tool_name == get_connector_discovery_tool(connector.ref)


def is_dynamic_connector_tool(tool_name: str) -> bool:
    """Return whether a non-static tool uses a dynamic connector source."""
    if tool_name in _CONNECTORS_BY_TOOL or is_connector_discovery_tool(tool_name):
        return False
    return _resolve_connector(tool_name) is not None


def _resolve_connector(tool_name: str) -> ConnectorDefinition | None:
    """Resolve static tools first, then the most specific dynamic namespace."""
    if connector := _CONNECTORS_BY_TOOL.get(tool_name):
        return connector
    connector_ref, separator, _ = tool_name.rpartition("_")
    while separator:
        connector = _CONNECTORS_BY_REF.get(connector_ref)
        if (
            connector is not None
            and connector.tool_source is not None
            and len(tool_name) > len(connector_ref) + 1
        ):
            return connector
        connector_ref, separator, _ = connector_ref.rpartition("_")
    return None


def get_oauth_flow(connector_ref: str) -> OAuthFlow:
    """Return the OAuth flow configured for a connector reference."""
    flow = OAUTH_FLOWS.get(connector_ref)
    if flow is None:
        raise ValueError(f"Unsupported OAuth connector '{connector_ref}'.")
    return flow


def has_builtin_connector(connector_ref: str) -> bool:
    """Return whether a reference identifies a connector without stored credentials."""
    connector = _CONNECTORS_BY_REF.get(connector_ref)
    return connector is not None and not connector.requires_credentials
