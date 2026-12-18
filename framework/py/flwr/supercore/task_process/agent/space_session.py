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
"""Space AgentApp session capabilities."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from logging import ERROR
from typing import cast

from flwr.agentapp import AgentGrid
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    GetConnectorToolPermissionsRequest,
    GetSpaceEventsRequest,
    ListAgentConnectorsRequest,
    PullTaskInputResponse,
)
from flwr.supercore import log
from flwr.supercore.runtime import RuntimeHttpClient
from flwr.supercore.task_process.connector.automation import START_AUTOMATION_TOOL_NAME
from flwr.supercore.task_process.connector.registry import (
    get_connector_ref,
    has_builtin_connector,
)
from flwr.supercore.typing import JSONArray, JSONObject
from flwr.supercore.utils import strict_json_loads
from flwr.superlink.grid import HttpGrid

from .files import RuntimeAgentFiles
from .session import (
    AgentRuntime,
    RuntimeAgentConnectors,
    RuntimeAgentEvents,
    RuntimeAgentSession,
)
from .space import RuntimeAgentSpace


@dataclass
class _SharedConnectorTool:
    """One execution schema and the accounts that advertise it."""

    tool: JSONObject
    connections: dict[int, str] = field(default_factory=dict)

    def model_tool(self, name: str) -> JSONObject:
        """Extend the native argument schema with Flower's account selector."""
        parameters = cast(JSONObject, self.tool["parameters"])
        properties = cast(JSONObject, parameters.get("properties", {}))
        required = cast(JSONArray, parameters.get("required", []))
        return {
            "type": "function",
            "name": name,
            "description": self.tool.get("description", ""),
            "strict": self.tool.get("strict", False),
            "parameters": {
                **parameters,
                "properties": {
                    **properties,
                    "connector_id": {
                        "type": "string",
                        "enum": [
                            str(connector_id) for connector_id in self.connections
                        ],
                        "description": "; ".join(
                            f"{connector_id}: {display_name}"
                            for connector_id, display_name in self.connections.items()
                        ),
                    },
                },
                "required": ["connector_id", *required],
            },
        }


class SpaceEvents(RuntimeAgentEvents):
    """Read Space events while retaining event publication and compaction."""

    def get_trace(
        self,
        *,
        event_types: Sequence[str] | None = None,
        after_event_id: int | None = None,
        before_event_id: int | None = None,
        last_n: int | None = None,
    ) -> list[JSONObject]:
        """Get matching events from the authenticated task's Space."""
        response = self._stub.GetSpaceEvents(
            GetSpaceEventsRequest(
                # An empty list means no filtering by event type.
                event_types=event_types or [],
                after_event_id=after_event_id,
                before_event_id=before_event_id,
                last_n=0 if last_n is None else last_n,
            )
        )
        return [
            {
                "id": event.id,
                "timestamp": event.timestamp,
                "run_id": event.run_id,
                "task_id": event.task_id,
                "event": event.event,
                "data": strict_json_loads(event.data),
            }
            for event in response.events
        ]


class _SpaceAgentConnectors(RuntimeAgentConnectors):
    """Expose built-ins and the Space agent's own connections."""

    def __init__(self, agent_runtime: AgentRuntime, stub: RuntimeHttpClient) -> None:
        super().__init__(agent_runtime)
        self._stub = stub
        self._tool_calls: dict[str, tuple[str, dict[str, int]]] = {}

    def get_connections(self) -> list[JSONObject]:
        """Read current connection metadata from the task-authenticated Runtime."""
        return [
            {
                "connector_id": connector.connector_id,
                "connector_ref": connector.connector_ref,
                "display_name": connector.display_name,
                "description": connector.description,
            }
            for connector in self._stub.ListAgentConnectors(
                ListAgentConnectorsRequest()
            ).connectors
        ]

    def get_tool_permissions(
        self, connector_ids: Sequence[int]
    ) -> dict[int, dict[str, str]]:
        """Read live grants for the Space agent's requested connections."""
        response = self._stub.GetConnectorToolPermissions(
            GetConnectorToolPermissionsRequest(connector_ids=connector_ids)
        )
        # Keep the AgentApp API independent of Runtime's protobuf response shape.
        return {
            item.connector_id: dict(item.permissions)
            for item in response.connector_permissions
        }

    def tools(self, names: Sequence[str], refresh: bool = False) -> list[JSONObject]:
        """Build a flat Responses tool list and its matching routing table."""
        # Fetch account metadata once when a requested connector needs a connection.
        connections = (
            self.get_connections()
            if any(
                not has_builtin_connector(name) and name != START_AUTOMATION_TOOL_NAME
                for name in names
            )
            else []
        )
        tools: list[JSONObject] = []
        tool_calls: dict[str, tuple[str, dict[str, int]]] = {}
        for name in dict.fromkeys(names):
            if name == START_AUTOMATION_TOOL_NAME or has_builtin_connector(name):
                tools.extend(
                    self._agent_runtime.get_connector_tools(name, refresh=refresh)
                )
                continue
            # Each discovered action has one stable alias across its accounts.
            for tool_name, group in self._tool_groups(
                name, connections, refresh
            ).items():
                alias = _shared_tool_name(name, tool_name)
                if alias is None:
                    log(
                        ERROR,
                        "Skipping connector tool %s with invalid name.",
                        tool_name,
                    )
                    continue
                # Route the model's alias and string account ID to Runtime values.
                tool_calls[alias] = (
                    tool_name,
                    {
                        str(connector_id): connector_id
                        for connector_id in group.connections
                    },
                )
                tools.append(group.model_tool(alias))
        # Check for collisions across providers and built-ins before saving the routes.
        if len({cast(str, tool["name"]) for tool in tools}) != len(tools):
            raise ValueError("Conflicting connection tool names.")
        # A new list replaces its routes so removed accounts cannot be selected.
        self._tool_calls = tool_calls
        return tools

    def _tool_groups(
        self, connector_ref: str, connections: Sequence[JSONObject], refresh: bool
    ) -> dict[str, _SharedConnectorTool]:
        """Collect accounts that expose one agreed schema per provider action."""
        groups: dict[str, tuple[str, _SharedConnectorTool] | None] = {}
        for connection in connections:
            if connection["connector_ref"] != connector_ref:
                continue
            connector_id = cast(int, connection["connector_id"])
            # Accounts on the same provider can expose different tool catalogs.
            try:
                tools = self._agent_runtime.get_connector_tools(
                    connector_ref,
                    refresh=refresh,
                    connector_id=connector_id,
                )
            except Exception:  # pylint: disable=broad-exception-caught
                log(
                    ERROR,
                    "Skipping failed tool discovery for %s connection %d.",
                    connector_ref,
                    connector_id,
                )
                continue
            for tool in tools:
                signature = _tool_signature(tool)
                if signature is None:
                    log(
                        ERROR,
                        "Skipping incompatible tool schema for %s connection %d.",
                        connector_ref,
                        connector_id,
                    )
                    continue
                # Runtime discovery validates the execution name.
                tool_name = cast(str, tool["name"])
                entry = groups.setdefault(
                    tool_name, (signature, _SharedConnectorTool(tool))
                )
                # A conflict excludes the action for the rest of this discovery pass.
                if entry is None:
                    continue
                group_signature, group = entry
                if signature != group_signature:
                    log(
                        ERROR,
                        "Skipping connector tool %s with conflicting schemas.",
                        tool_name,
                    )
                    groups[tool_name] = None
                    continue
                group.connections[connector_id] = cast(str, connection["display_name"])
        return {name: entry[1] for name, entry in groups.items() if entry is not None}

    def call(self, tool_call: JSONObject) -> JSONObject:
        """Route advertised tools to their connection and reject federation tools."""
        name = cast(str, tool_call["name"])
        # The advertised alias maps to the Runtime name and eligible accounts.
        route = self._tool_calls.get(name)
        if route is None:
            # Built-ins and automation use the parent session's routing.
            normalized = name.strip().lower()
            if normalized == START_AUTOMATION_TOOL_NAME or has_builtin_connector(
                get_connector_ref(normalized)
            ):
                return super().call(tool_call)
            raise ValueError(f"Tool '{name}' is not available in this Space session.")
        tool_name, connection_ids = route
        arguments = tool_call["arguments"]
        if isinstance(arguments, str):
            arguments = strict_json_loads(arguments)
        if not isinstance(arguments, dict):
            raise ValueError("Connector tool arguments must be a JSON object.")

        # Extract the routing argument from a copy of the model's arguments.
        native_arguments = dict(arguments)
        selected = native_arguments.pop("connector_id", None)
        # Only accounts advertised for this tool definition are eligible.
        if not isinstance(selected, str) or selected not in connection_ids:
            raise ValueError(f"Tool '{name}' requires an advertised connector_id.")
        # Execute using the Runtime name and record the alias in the activity event.
        return self._agent_runtime.call_connector_with_events(
            name=tool_name,
            call_id=cast(str, tool_call["call_id"]),
            arguments=native_arguments,
            connector_id=connection_ids[selected],
            event_name=name,
        )


def _tool_signature(tool: JSONObject) -> str | None:
    """Return a grouping key for a schema that can accept an account selector."""
    # The selector is added as a property of the top-level arguments object.
    parameters = tool.get("parameters")
    if not isinstance(parameters, dict) or parameters.get("type") != "object":
        return None
    properties = parameters.get("properties", {})
    required = parameters.get("required", [])
    # Check the fields we extend and reserve connector_id for routing.
    if (
        not isinstance(properties, dict)
        or not isinstance(required, list)
        or any(not isinstance(field_name, str) for field_name in required)
        or "connector_id" in properties
        or "connector_id" in required
    ):
        return None
    # Normalize field order for comparison and preserve the advertised schema.
    normalized = {**parameters, "required": sorted(cast(list[str], required))}
    # Strictness affects validation and must match across accounts.
    return json.dumps([normalized, tool.get("strict", False)], sort_keys=True)


def _shared_tool_name(connector_ref: str, tool_name: str) -> str | None:
    """Keep names provider-prefixed and valid for Open Responses."""
    # Discovery names already include the provider prefix.
    action_name = tool_name.removeprefix(f"{connector_ref}_")
    name = f"{connector_ref}__{action_name}"
    return name if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) else None


class _SpaceAgentGrid(AgentGrid):
    """Disable federation Grid tools for Space sessions."""

    def tools(self) -> list[JSONObject]:
        """Expose no federation Grid tool schemas."""
        return []

    def call(self, tool_call: JSONObject) -> JSONObject:
        """Reject Grid calls before making Runtime requests."""
        raise NotImplementedError(
            "Space sessions do not support federation Grid tools."
        )


def create_space_session(
    grid: HttpGrid, events: SpaceEvents, task_input: PullTaskInputResponse
) -> RuntimeAgentSession:
    """Initialize a session whose AgentApp retrieves its own Space messages.

    Parameters
    ----------
    grid : HttpGrid
        Task-authenticated Runtime connection.
    events : SpaceEvents
        Task event publisher shared with the worker lifecycle.
    task_input : PullTaskInputResponse
        Accepted Run and Task identifiers.

    Returns
    -------
    RuntimeAgentSession
        Session with agent-owned connections, built-ins, and federation Grid disabled.
    """
    stub = grid._runtime_client  # pylint: disable=protected-access
    runtime = AgentRuntime(
        stub=stub,
        run_id=task_input.run.run_id,
        task_id=task_input.task_id,
        events=events,
    )
    return RuntimeAgentSession(
        prompt="",
        connectors=_SpaceAgentConnectors(runtime, stub),
        events=events,
        grid=_SpaceAgentGrid(),
        files=RuntimeAgentFiles(stub),
        space=RuntimeAgentSpace(stub, events),
        identity=task_input.agent if task_input.HasField("agent") else None,
    )
