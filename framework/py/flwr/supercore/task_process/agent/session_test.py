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
# pylint: disable=too-many-lines
"""Runtime AgentApp session tests."""

from logging import ERROR
from unittest.mock import Mock, call, patch
from uuid import uuid4

import httpx
import pytest

from flwr.agentapp import RUN_SUMMARY_EVENT_TYPES, AgentFiles
from flwr.common.serde import user_config_to_proto
from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    Agent,
    AgentConfig,
    StartAutomationRequest,
    StartAutomationResponse,
    StartRunRequest,
)
from flwr.proto.file_pb2 import File, FileMetadata  # pylint: disable=E0611
from flwr.proto.runseries_pb2 import CompactedContext  # pylint: disable=E0611
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    ConnectorToolPermissions,
    CreateTaskRequest,
    DeleteFileRequest,
    GetCompactedContextsRequest,
    GetCompactedContextsResponse,
    GetConnectorToolPermissionsRequest,
    GetConnectorToolPermissionsResponse,
    GetFileRequest,
    GetFileResponse,
    GetRunSeriesEventsRequest,
    GetRunSeriesEventsResponse,
    GetSpaceEventsRequest,
    GetSpaceEventsResponse,
    ListFilesRequest,
    ListFilesResponse,
    PullTaskInputResponse,
    PushTaskEventsRequest,
    PutCompactedContextRequest,
    PutFileRequest,
    PutFileResponse,
)
from flwr.proto.space_pb2 import (  # pylint: disable=E0611
    GetSpaceItemsRequest,
    GetSpaceItemsResponse,
    SendSpaceItemRequest,
    SendSpaceItemResponse,
    SpaceItem,
    SpaceParticipant,
)
from flwr.proto.task_pb2 import TaskEvent  # pylint: disable=E0611
from flwr.supercore.constant import TaskType
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.retry import make_simple_http_retry_invoker
from flwr.supercore.runtime import RuntimeHttpClient
from flwr.supercore.task_identity import TaskIdentity
from flwr.supercore.task_process.connector import registry as connector_registry
from flwr.supercore.task_process.connector.automation import START_AUTOMATION_TOOL_NAME
from flwr.supercore.typing import JSONObject
from flwr.supercore.utils import strict_json_loads

from . import session as agent_session
from .files import RuntimeAgentFiles
from .session import (
    AgentRuntime,
    RuntimeAgentConnectors,
    RuntimeAgentEvents,
    RuntimeAgentSession,
)
from .space_session import SpaceEvents, create_space_session


@pytest.fixture(autouse=True)
def task_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the task identity used by Agent task messages."""
    monkeypatch.setattr(TaskIdentity, "_task_id", 789)
    monkeypatch.setattr(TaskIdentity, "_run_id", 123)
    monkeypatch.setattr(TaskIdentity, "_node_id", 456)


def test_emit_event_pushes_task_event() -> None:
    """Emit should translate a structured run event to the Runtime API."""
    stub = Mock()
    events = RuntimeAgentEvents(stub)
    event: JSONObject = {
        "type": "response.output_text.delta",
        "content": {"delta": "Hello"},
    }

    events.emit(event)
    content = event["content"]
    assert isinstance(content, dict)
    content["delta"] = "Changed"
    events.close()

    expected_event = TaskEvent(
        event="response.output_text.delta",
        data=('{"type":"response.output_text.delta","content":{"delta":"Hello"}}'),
    )
    stub.PushTaskEvents.assert_called_once_with(
        PushTaskEventsRequest(events=[expected_event])
    )


def test_runtime_agent_session_exposes_prompt() -> None:
    """Expose the initial prompt without additional runtime calls."""
    files = RuntimeAgentFiles(Mock())
    session = RuntimeAgentSession(
        prompt="Initial prompt",
        connectors=Mock(),
        events=Mock(),
        grid=Mock(),
        files=files,
    )

    assert session.prompt == "Initial prompt"
    assert session.identity is None
    assert session.space is None
    assert session.files is files


def test_space_session_exposes_agent_identity() -> None:
    """Expose the full agent identity supplied with the task input."""
    identity = Agent(
        id=str(uuid4()),
        config=AgentConfig(
            name="Research", app_spec="@flower/research", description="Cite sources."
        ),
    )
    task_input = PullTaskInputResponse(agent=identity)
    agent = create_space_session(Mock(_runtime_client=Mock()), Mock(), task_input)

    assert agent.identity == identity
    assert agent.identity is not None
    assert agent.identity.config.description == "Cite sources."
    assert isinstance(agent.files, AgentFiles)


@pytest.mark.parametrize("data", [None, b"", b"memory"])
def test_runtime_files_get(data: bytes | None) -> None:
    """Distinguish missing files from empty files and retain revision metadata."""
    client = Mock()
    file = (
        File(metadata=FileMetadata(key="memory.md", revision=7), data=data)
        if data is not None
        else None
    )
    client.GetFile.return_value = GetFileResponse(file=file)
    agent = create_space_session(
        Mock(_runtime_client=client), Mock(), PullTaskInputResponse()
    )

    assert agent.files.get("memory.md") == file
    client.GetFile.assert_called_once_with(GetFileRequest(key="memory.md"))


@pytest.mark.parametrize("revision", [None, 0, 7])
def test_runtime_files_put(revision: int | None) -> None:
    """Preserve create-only and explicit revision preconditions, including zero."""
    client = Mock()
    client.PutFile.return_value = PutFileResponse(revision=8)

    assert (
        RuntimeAgentFiles(client).put("memory.md", b"", expected_revision=revision) == 8
    )
    client.PutFile.assert_called_once_with(
        PutFileRequest(key="memory.md", data=b"", expected_revision=revision)
    )
    assert client.PutFile.call_args.args[0].HasField("expected_revision") == (
        revision is not None
    )


@pytest.mark.parametrize("limit", [None, 0, 2])
def test_runtime_files_list_and_delete(limit: int | None) -> None:
    """Keep pagination metadata and require the caller's revision for deletion."""
    client = Mock()
    metadata = FileMetadata(key="notes/a", revision=7, size_bytes=4)
    client.ListFiles.return_value = ListFilesResponse(
        files=[metadata], next_start_after="notes/a"
    )
    files = RuntimeAgentFiles(client)

    assert files.list(prefix="notes/", start_after="notes/0", limit=limit) == (
        [metadata],
        "notes/a",
    )
    client.ListFiles.assert_called_once_with(
        ListFilesRequest(prefix="notes/", start_after="notes/0", limit=limit)
    )
    files.delete(metadata.key, expected_revision=metadata.revision)
    client.DeleteFile.assert_called_once_with(
        DeleteFileRequest(key="notes/a", expected_revision=7)
    )


@pytest.mark.parametrize("operation", ["put", "delete"])
def test_runtime_files_propagate_conflicts(operation: str) -> None:
    """Leave conflict handling to the AgentApp without retrying the write."""
    client = Mock()
    error = httpx.HTTPStatusError(
        "Revision conflict",
        request=httpx.Request("POST", "http://runtime"),
        response=httpx.Response(409),
    )
    rpc = client.PutFile if operation == "put" else client.DeleteFile
    rpc.side_effect = error
    files = RuntimeAgentFiles(client)

    with pytest.raises(httpx.HTTPStatusError) as caught:
        if operation == "put":
            files.put("memory.md", b"updated", expected_revision=7)
        else:
            files.delete("memory.md", expected_revision=7)

    assert caught.value is error
    assert rpc.call_count == 1


def test_space_session_reads_items() -> None:
    """Forward item filters and preserve typed and authorless inputs."""
    stub = Mock()
    stub.GetSpaceItems.return_value = GetSpaceItemsResponse(
        items=[
            SpaceItem(
                id=1,
                type="message",
                author=SpaceParticipant(flwr_aid="alice"),
                content="Hi",
            ),
            SpaceItem(id=2, type="automation", content="Run now"),
        ]
    )
    agent = create_space_session(
        Mock(_runtime_client=stub), Mock(), PullTaskInputResponse()
    )
    assert agent.space is not None

    items = agent.space.get_items(limit=2, before_id=3, after_id=0, unread_only=True)

    stub.GetSpaceItems.assert_called_once_with(
        GetSpaceItemsRequest(limit=2, before_id=3, after_id=0, unread_only=True)
    )
    assert [(item["id"], item["type"]) for item in items] == [
        (1, "message"),
        (2, "automation"),
    ]
    assert items[0]["author"] == {"flwr_aid": "alice"}
    assert "author" not in items[1]


def test_space_session_sends_item() -> None:
    """Publish a message item directly."""
    stub, events = Mock(), Mock()
    agent_id = str(uuid4())
    stub.SendSpaceItem.return_value = SendSpaceItemResponse(
        item=SpaceItem(
            id=7,
            type="message",
            author=SpaceParticipant(agent_id=agent_id),
            content="Hello",
        )
    )
    agent = create_space_session(
        Mock(_runtime_client=stub), events, PullTaskInputResponse()
    )
    assert agent.space is not None

    item = agent.space.send_item("Hello")

    stub.SendSpaceItem.assert_called_once_with(SendSpaceItemRequest(content="Hello"))
    assert item["type"] == "message" and item["author"] == {"agent_id": agent_id}
    assert [tool["name"] for tool in agent.space.tools()] == ["send_space_message"]


@pytest.mark.parametrize("arguments", [{"content": "Hello"}, '{"content":"Hello"}'])
def test_space_session_model_tool_sends_item(arguments: JSONObject | str) -> None:
    """Publish through a model tool using the server-assigned author."""
    stub, events = Mock(), Mock()
    agent_id = str(uuid4())
    stub.SendSpaceItem.return_value = SendSpaceItemResponse(
        item=SpaceItem(
            id=7,
            type="message",
            author=SpaceParticipant(agent_id=agent_id),
            content="Hello",
        )
    )
    agent = create_space_session(
        Mock(_runtime_client=stub), events, PullTaskInputResponse()
    )
    assert agent.space is not None
    assert [tool["name"] for tool in agent.space.tools()] == ["send_space_message"]
    output = agent.space.call(
        {
            "name": "send_space_message",
            "call_id": "call-1",
            "arguments": arguments,
        }
    )
    events.emit.assert_called_with(output)
    assert strict_json_loads(str(output["output"])) == {
        "id": 7,
        "space_id": "",
        "type": "message",
        "author": {"agent_id": agent_id},
        "created_at": "",
        "content": "Hello",
    }
    stub.SendSpaceItem.assert_called_once_with(SendSpaceItemRequest(content="Hello"))


def test_close_drains_events_before_worker_stops() -> None:
    """Close should publish queued events before stopping the worker."""
    stub = Mock()
    with patch("flwr.supercore.task_process.agent.session.Thread") as thread_cls:
        thread_cls.return_value.is_alive.return_value = False
        events = RuntimeAgentEvents(stub)
        worker_target = thread_cls.call_args.kwargs["target"]
        thread_cls.return_value.join.side_effect = lambda _timeout: worker_target()

        event: JSONObject = {
            "type": "response.output_text.delta",
            "delta": "Hello",
        }
        events.emit(event)
        events.close()

    expected_event = TaskEvent(
        event="response.output_text.delta",
        data='{"type":"response.output_text.delta","delta":"Hello"}',
    )
    stub.PushTaskEvents.assert_called_once_with(
        PushTaskEventsRequest(events=[expected_event])
    )


def test_emit_event_requires_type() -> None:
    """Emit should reject events without a valid type."""
    stub = Mock()
    events = RuntimeAgentEvents(stub)

    with pytest.raises(
        ValueError, match="Run event requires a non-empty string 'type' field"
    ):
        events.emit({"message": "Hello"})
    events.close()

    stub.PushTaskEvents.assert_not_called()


def test_get_trace_forwards_filters_and_decodes_events() -> None:
    """Forward event filters and return parsed event envelopes."""
    stub = Mock()
    stub.GetRunSeriesEvents.return_value = GetRunSeriesEventsResponse(
        events=[
            TaskEvent(
                id=12,
                timestamp="2026-09-08T12:00:00+00:00",
                run_id=34,
                task_id=56,
                event="response.completed",
                data='{"type":"response.completed","response":{"id":"resp_1"}}',
            )
        ]
    )
    events = RuntimeAgentEvents(stub)

    trace = events.get_trace(
        event_types=RUN_SUMMARY_EVENT_TYPES,
        after_event_id=10,
        before_event_id=20,
        last_n=1,
    )
    events.close()

    stub.GetRunSeriesEvents.assert_called_once_with(
        GetRunSeriesEventsRequest(
            event_types=RUN_SUMMARY_EVENT_TYPES,
            after_event_id=10,
            before_event_id=20,
            last_n=1,
        )
    )
    assert trace == [
        {
            "id": 12,
            "timestamp": "2026-09-08T12:00:00+00:00",
            "run_id": 34,
            "task_id": 56,
            "event": "response.completed",
            "data": {"type": "response.completed", "response": {"id": "resp_1"}},
        }
    ]


def test_get_trace_without_filters_requests_all_events() -> None:
    """Keep the default request unfiltered."""
    stub = Mock()
    stub.GetRunSeriesEvents.return_value = GetRunSeriesEventsResponse()
    events = RuntimeAgentEvents(stub)

    assert events.get_trace() == []
    events.close()

    stub.GetRunSeriesEvents.assert_called_once_with(GetRunSeriesEventsRequest())


def test_space_get_trace_forwards_filters_and_decodes_events() -> None:
    """Let Runtime filter before limiting, then decode the returned events."""
    stub = Mock()
    stub.GetSpaceEvents.return_value = GetSpaceEventsResponse(
        events=[
            TaskEvent(id=12, event="message", data='{"type":"message"}'),
        ]
    )
    events = SpaceEvents(stub)

    trace = events.get_trace(
        event_types=["message"], after_event_id=9, before_event_id=14, last_n=1
    )
    events.close()

    stub.GetSpaceEvents.assert_called_once_with(
        GetSpaceEventsRequest(
            event_types=["message"], after_event_id=9, before_event_id=14, last_n=1
        )
    )
    stub.GetRunSeriesEvents.assert_not_called()
    assert trace == [
        {
            "id": 12,
            "timestamp": "",
            "run_id": 0,
            "task_id": 0,
            "event": "message",
            "data": {"type": "message"},
        }
    ]


def test_space_get_trace_without_event_types_forwards_last_n() -> None:
    """Let the endpoint select the newest events when no type filter is set."""
    stub = Mock()
    stub.GetSpaceEvents.return_value = GetSpaceEventsResponse()
    events = SpaceEvents(stub)

    assert events.get_trace(last_n=2) == []
    events.close()

    stub.GetSpaceEvents.assert_called_once_with(GetSpaceEventsRequest(last_n=2))


def test_get_compacted_contexts_returns_without_emitting() -> None:
    """Return summaries without publishing a run event."""
    stub = Mock()
    agent_id = str(uuid4())
    stub.GetCompactedContexts.return_value = GetCompactedContextsResponse(
        contexts=[
            CompactedContext(
                id=12,
                agent_id=agent_id,
                through_event_id=9,
                text="Private summary",
                created_at="2026-10-16T12:00:00+00:00",
                token_count=123,
            )
        ]
    )
    events = RuntimeAgentEvents(stub)

    with patch.object(events, "emit") as emit:
        contexts = events.get_compacted_contexts(limit=2, before_context_id=20)
    events.close()

    stub.GetCompactedContexts.assert_called_once_with(
        GetCompactedContextsRequest(limit=2, before_context_id=20)
    )
    assert contexts == [
        {
            "id": 12,
            "agent_id": agent_id,
            "through_event_id": 9,
            "text": "Private summary",
            "created_at": "2026-10-16T12:00:00+00:00",
            "token_count": 123,
        }
    ]
    emit.assert_not_called()


def test_put_compacted_context_forwards_without_emitting() -> None:
    """Forward the summary without publishing a run event."""
    stub = Mock()
    events = RuntimeAgentEvents(stub)

    with patch.object(events, "emit") as emit:
        events.put_compacted_context(
            through_event_id=9, text="Private summary", token_count=123
        )
    events.close()

    stub.PutCompactedContext.assert_called_once_with(
        PutCompactedContextRequest(
            context=CompactedContext(
                through_event_id=9, text="Private summary", token_count=123
            )
        )
    )
    emit.assert_not_called()


def test_put_compacted_context_propagates_error_without_emitting() -> None:
    """Preserve the request failure without publishing a run event."""
    stub = Mock()
    error = RuntimeError("Write failed")
    stub.PutCompactedContext.side_effect = error
    events = RuntimeAgentEvents(stub)

    with patch.object(events, "emit") as emit:
        with pytest.raises(RuntimeError) as caught:
            events.put_compacted_context(
                through_event_id=9, text="Private summary", token_count=123
            )
    events.close()

    assert caught.value is error
    emit.assert_not_called()


def test_agent_events_and_connector_items_use_same_publisher() -> None:
    """Publish explicit AgentApp events and connector items through one publisher."""
    stub = Mock()
    events = Mock()
    agent_runtime = AgentRuntime(
        stub=stub,
        run_id=123,
        task_id=789,
        start_run_request=StartRunRequest(),
        events=events,
    )
    model_event: JSONObject = {
        "type": "response.output_text.delta",
        "delta": "Hello",
    }
    connector_event: JSONObject = {
        "type": "function_call",
        "call_id": "call-1",
        "name": "web_search",
        "arguments": '{"query":"Flower"}',
    }

    events.emit(model_event)
    agent_runtime.push_run_events([connector_event])

    assert events.emit.call_args_list == [
        call(model_event),
        call(connector_event),
    ]


def test_start_automation_tool_exposes_title_input_and_schedule() -> None:
    """Keep the embedded run request out of the model-facing schema."""
    # Prepare
    expected_properties = {"title", "input", "start_at", "fixed_interval", "max_runs"}

    # Execute
    tool = connector_registry.get_connector_tools(START_AUTOMATION_TOOL_NAME)[0]
    parameters = tool["parameters"]

    # Assert
    assert tool["strict"] is False
    assert isinstance(parameters, dict)
    properties = parameters["properties"]
    assert isinstance(properties, dict)
    assert set(properties) == expected_properties
    assert parameters["required"] == ["title", "input", "start_at"]


def test_runtime_connectors_expand_one_connector_into_multiple_tools() -> None:
    """One connector reference can advertise multiple model-facing tools."""
    runtime = Mock()
    connectors = RuntimeAgentConnectors(runtime)
    tools: list[JSONObject] = [
        {"type": "function", "name": "example_search"},
        {"type": "function", "name": "example_read"},
    ]

    runtime.get_connector_tools.return_value = tools
    assert connectors.tools(["example"]) == tools
    runtime.get_connector_tools.assert_called_once_with("example", refresh=False)


def test_space_shares_tool_schemas_and_routes_calls_by_connection() -> None:
    """Send the selected account to Runtime and only native arguments to MCP."""
    stub = Mock()
    stub.ListAgentConnectors.return_value.connectors = [
        Mock(connector_id=42, connector_ref="github", display_name="GitHub · work"),
        Mock(connector_id=73, connector_ref="github", display_name="GitHub · personal"),
    ]
    events = Mock()
    agent = create_space_session(
        Mock(_runtime_client=stub), events, PullTaskInputResponse()
    )
    parameters: JSONObject = {
        "type": "object",
        "properties": {"owner": {"type": "string"}, "repo": {"type": "string"}},
        "required": ["repo", "owner"],
    }
    list_issues: JSONObject = {
        "name": "github_list_issues",
        "parameters": parameters,
    }
    reordered_list_issues: JSONObject = {
        **list_issues,
        "parameters": {**parameters, "required": ["owner", "repo"]},
    }
    with patch.object(
        agent_session,
        "call_connector",
        side_effect=[[list_issues], [reordered_list_issues], {"issues": []}],
    ) as invoke:
        web_search, tool = agent.connectors.tools(["web_search", "github"])
        assert web_search == connector_registry.get_connector_tools("web_search")[0]
        assert tool["name"] == "github__list_issues"
        tool_parameters = tool["parameters"]
        assert isinstance(tool_parameters, dict)
        assert tool_parameters["required"] == ["connector_id", "repo", "owner"]
        with pytest.raises(ValueError, match="requires an advertised connector_id"):
            agent.connectors.call(
                {
                    "name": tool["name"],
                    "call_id": "rejected",
                    "arguments": {"connector_id": "99"},
                }
            )
        assert invoke.call_count == 2  # Discovery only.

        agent.connectors.call(
            {
                "name": tool["name"],
                "call_id": "call-1",
                "arguments": '{"connector_id":"73","owner":"flwrlabs","repo":"flower"}',
            }
        )

    invoke.assert_called_with(
        stub,
        connector_ref="github",
        name="github_list_issues",
        call_id="call-1",
        arguments={"owner": "flwrlabs", "repo": "flower"},
        connector_id=73,
    )
    recorded_call = events.emit.call_args_list[0].args[0]
    assert recorded_call["name"] == "github__list_issues"
    assert strict_json_loads(recorded_call["arguments"]) == {
        "connector_id": "73",
        "owner": "flwrlabs",
        "repo": "flower",
    }


def test_space_discovery_failure_does_not_hide_healthy_connections(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Keep tools from a healthy account when another account's discovery fails."""
    stub = Mock()
    stub.ListAgentConnectors.return_value.connectors = [
        Mock(
            connector_id=connector_id,
            connector_ref="github",
            display_name="Account",
            description="",
        )
        for connector_id in (1, 2)
    ]
    agent = create_space_session(
        Mock(_runtime_client=stub), Mock(), PullTaskInputResponse()
    )
    with patch.object(
        AgentRuntime,
        "get_connector_tools",
        side_effect=[
            RuntimeError("credential-secret"),
            [{"name": "github_search", "parameters": {"type": "object"}}],
        ],
    ) as discover:
        tools = agent.connectors.tools(["github"])
    assert [tool["name"] for tool in tools] == ["github__search"]
    assert [item.kwargs["connector_id"] for item in discover.call_args_list] == [1, 2]
    assert "github connection 1" in caplog.text
    assert "credential-secret" not in caplog.text


def test_space_session_reads_current_tool_permissions() -> None:
    """Expose Runtime grant reads through the AgentApp connector session."""
    stub = Mock()
    expected = GetConnectorToolPermissionsResponse(
        connector_permissions=[
            ConnectorToolPermissions(
                connector_id=42,
                permissions={"search": "allow_always", "delete": "disabled"},
            ),
            ConnectorToolPermissions(connector_id=73),
        ],
    )
    stub.GetConnectorToolPermissions.return_value = expected
    agent = create_space_session(
        Mock(_runtime_client=stub), Mock(), PullTaskInputResponse()
    )

    assert agent.connectors.get_tool_permissions([42, 73, 99]) == {
        42: {"search": "allow_always", "delete": "disabled"},
        73: {},
    }
    stub.GetConnectorToolPermissions.assert_called_once_with(
        GetConnectorToolPermissionsRequest(connector_ids=[42, 73, 99])
    )


@pytest.mark.parametrize("title", ["  Daily summary  ", "", "   "])
def test_call_automation_embeds_input_in_control_request(title: str) -> None:
    """Embed input and leave title normalization to the Runtime API."""
    # Prepare
    stub = Mock()
    stub.StartAutomation.return_value = StartAutomationResponse()
    start_run_request = StartRunRequest(
        app_spec="example/app",
        override_config=user_config_to_proto({"existing": "value"}),
        federation="@account/federation",
        series_id=2,
    )
    agent_runtime = AgentRuntime(
        stub=stub,
        run_id=123,
        task_id=789,
        start_run_request=start_run_request,
        events=Mock(),
    )
    arguments: JSONObject = {
        "title": title,
        "input": "Do work",
        "start_at": "2026-07-28T12:00:00Z",
        "fixed_interval": 60,
        "max_runs": 3,
    }

    # Execute
    with patch.object(agent_runtime, "push_run_events") as push_run_events:
        agent_runtime.call_automation_with_events(call_id="call-1", arguments=arguments)

    # Assert
    request = stub.StartAutomation.call_args.args[0]
    assert request == StartAutomationRequest(
        title=title,
        start_at="2026-07-28T12:00:00Z",
        fixed_interval=60,
        max_runs=3,
        start_run_request=StartRunRequest(
            app_spec="example/app",
            override_config=user_config_to_proto({"existing": "value"}),
            federation="@account/federation",
            series_id=2,
            user_prompt="Do work",
        ),
    )
    items = [item.args[0][0] for item in push_run_events.call_args_list]
    assert [item["type"] for item in items] == [
        "function_call",
        "function_call_output",
    ]
    assert items[0]["name"] == START_AUTOMATION_TOOL_NAME


def test_space_session_creates_automation() -> None:
    """Expose automation creation without a federation run request."""
    stub, events = Mock(), Mock()
    stub.StartAutomation.return_value = StartAutomationResponse(
        automation_id=42, next_run_at="2026-07-28T12:00:00+00:00"
    )
    agent = create_space_session(
        Mock(_runtime_client=stub), events, PullTaskInputResponse()
    )

    assert [
        tool["name"] for tool in agent.connectors.tools([START_AUTOMATION_TOOL_NAME])
    ] == [START_AUTOMATION_TOOL_NAME]
    output = agent.connectors.call(
        {
            "name": START_AUTOMATION_TOOL_NAME,
            "call_id": "call-1",
            "arguments": {
                "title": "Daily summary",
                "input": "Do work",
                "start_at": "2026-07-28T12:00:00Z",
            },
        }
    )

    stub.StartAutomation.assert_called_once_with(
        StartAutomationRequest(
            title="Daily summary",
            start_at="2026-07-28T12:00:00Z",
            start_run_request=StartRunRequest(user_prompt="Do work"),
        )
    )
    output_value = strict_json_loads(str(output["output"]))
    assert isinstance(output_value, dict)
    assert output_value["automation_id"] == 42
    assert events.emit.call_count == 2


@pytest.mark.parametrize(
    ("code", "recoverable"),
    [
        (ApiErrorCode.INVALID_AUTOMATION_REQUEST, True),
        (ApiErrorCode.NO_PERMISSIONS, False),
        (None, False),
    ],
)
def test_automation_only_recovers_confirmed_validation_errors(
    code: int | None, recoverable: bool
) -> None:
    """Return rejected arguments to the model while preserving uncertain failures."""
    details = "The next automation occurrence is outside the supported date range."
    error = (
        FlowerError(code, "Invalid request.", details)
        if code is not None
        else httpx.ReadTimeout("internal diagnostic")
    )
    stub, events = Mock(), Mock()
    stub.StartAutomation.side_effect = error
    agent = create_space_session(
        Mock(_runtime_client=stub), events, PullTaskInputResponse()
    )
    tool_call: JSONObject = {
        "name": START_AUTOMATION_TOOL_NAME,
        "call_id": "call-1",
        "arguments": {
            "title": "Daily evaluation",
            "input": "Evaluate Flower.",
            "start_at": "2030-12-04T09:00:00+01:00",
            "fixed_interval": 86400,
            "max_runs": 2147483647,
        },
    }
    if recoverable:
        output = agent.connectors.call(tool_call)
        assert output["type"] == "function_call_output"
        assert output["call_id"] == "call-1"
        assert strict_json_loads(str(output["output"])) == {
            "error": {"code": "invalid_automation_request", "message": details},
            "automation_created": False,
        }
        assert events.emit.call_args.args[0] == output
    else:
        with pytest.raises(type(error)) as caught:
            agent.connectors.call(tool_call)
        assert caught.value is error
        assert strict_json_loads(events.emit.call_args.args[0]["output"]) == {
            "error": {
                "code": "automation_error",
                "message": "Automation execution failed.",
            }
        }
    assert stub.StartAutomation.call_count == 1
    assert events.emit.call_count == 2


def test_connector_call_emits_standard_items() -> None:
    """Emit standard function call and output items."""
    agent_runtime = AgentRuntime(
        stub=Mock(),
        run_id=123,
        task_id=789,
        start_run_request=StartRunRequest(),
        events=Mock(),
    )
    arguments: JSONObject = {"query": "Flower"}

    with (
        patch.object(
            agent_runtime, "create_connector_response", return_value={"results": []}
        ),
        patch.object(agent_runtime, "push_run_events") as push_run_events,
    ):
        output = agent_runtime.call_connector_with_events(
            name="notion_search", call_id="call-1", arguments=arguments
        )

    assert output == {
        "type": "function_call_output",
        "call_id": "call-1",
        "output": '{"results":[]}',
    }
    assert push_run_events.call_args_list == [
        call(
            [
                {
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "notion_search",
                    "arguments": '{"query":"Flower"}',
                }
            ]
        ),
        call([output]),
    ]


@pytest.mark.parametrize(
    "code",
    [
        ApiErrorCode.RUNTIME_CONNECTOR_TOOL_NOT_ALLOWED,
        ApiErrorCode.RUNTIME_CONNECTOR_NOT_AVAILABLE,
    ],
)
def test_connector_call_only_recovers_tool_denials(code: ApiErrorCode) -> None:
    """Only a tool permission denial becomes a model-visible result."""
    events = Mock()
    runtime = AgentRuntime(stub=Mock(), run_id=123, task_id=789, events=events)
    connectors = RuntimeAgentConnectors(runtime)
    tool_call: JSONObject = {"name": "notion_search", "call_id": "c1", "arguments": {}}
    detail = "Tool 'notion_search' is not allowed on this connection."
    error = FlowerError(code, "Internal diagnostic.", public_details=detail)
    with patch.object(runtime, "create_connector_response", side_effect=error):
        if code == ApiErrorCode.RUNTIME_CONNECTOR_TOOL_NOT_ALLOWED:
            output = connectors.call(tool_call)
            assert output == events.emit.call_args.args[0]
            expected = {"code": "connector_tool_not_allowed", "message": detail}
        else:
            with pytest.raises(FlowerError) as caught:
                connectors.call(tool_call)
            assert caught.value is error
            expected = {
                "code": "connector_error",
                "message": "Connector execution failed.",
            }
    assert events.emit.call_count == 2
    event = events.emit.call_args.args[0]
    assert event["type"] == "function_call_output"
    assert event["call_id"] == "c1"
    assert strict_json_loads(event["output"]) == {"error": expected}


def test_create_connector_response_resolves_canonical_name() -> None:
    """Resolve normalized names and forward original dynamic names and arguments."""
    stub = Mock()
    agent_runtime = AgentRuntime(
        stub=stub,
        run_id=123,
        task_id=789,
        start_run_request=StartRunRequest(),
        events=Mock(),
    )
    # pylint: disable-next=protected-access
    agent_runtime._discovered_tools[("example", None)] = [{"name": "example_Search"}]
    with (
        patch.dict(
            connector_registry._CONNECTORS_BY_REF,  # pylint: disable=protected-access
            {"example": Mock(ref="example", tools=(), tool_source=Mock())},
        ),
        patch.object(agent_session, "call_connector", return_value="done") as invoke,
    ):
        output = agent_runtime.create_connector_response(
            name=" EXAMPLE_search ",
            call_id="call-1",
            arguments={"limit": 3},
        )

    invoke.assert_called_once_with(
        stub,
        connector_ref="example",
        name="example_Search",
        call_id="call-1",
        arguments={"limit": 3},
        connector_id=None,
    )
    assert output == "done"


@pytest.mark.parametrize(
    ("connector_ref", "tool_name"),
    [
        ("web_search", "web_search"),
        ("web_fetch", "web_fetch"),
        ("browser_use", "browser_use"),
        ("filesystem", "filesystem_list_directory"),
    ],
)
def test_space_builtin_connectors_forward_tool_calls(
    connector_ref: str, tool_name: str
) -> None:
    """Space built-ins forward the tool call and emit the usual events."""
    stub = Mock()
    grid = Mock(_runtime_client=stub)
    task_input = PullTaskInputResponse(task_id=789)
    task_input.run.run_id = 123
    events = Mock()
    agent = create_space_session(grid, events, task_input)

    with patch.object(agent_session, "call_connector", return_value="done") as invoke:
        output = agent.connectors.call(
            {"name": tool_name, "call_id": "call-1", "arguments": {}}
        )

    assert output["output"] == '"done"'
    invoke.assert_called_once_with(
        stub,
        connector_ref=connector_ref,
        name=tool_name,
        call_id="call-1",
        arguments={},
        connector_id=None,
    )
    assert events.emit.call_count == 2
    stub.StartAutomation.assert_not_called()


def test_runtime_discovers_and_caches_tools() -> None:
    """Discover once, return independent copies, and refresh explicitly."""
    runtime = AgentRuntime(
        stub=Mock(),
        run_id=123,
        task_id=789,
        start_run_request=StartRunRequest(),
        events=Mock(),
    )
    tools: list[JSONObject] = [{"name": "example_Read"}]
    with (
        patch.dict(
            connector_registry._CONNECTORS_BY_REF,  # pylint: disable=protected-access
            {"example": Mock(ref="example", tools=(), tool_source=Mock())},
        ),
        patch.object(
            runtime, "create_connector_response", return_value=tools
        ) as discover,
    ):
        connectors = RuntimeAgentConnectors(runtime)
        first = connectors.tools(["example"])
        assert first == [{"name": "example_read"}]
        first[0]["name"] = "Changed"
        assert connectors.tools(["example"]) == [{"name": "example_read"}]
        discover.assert_called_once()
        connectors.tools(["example"], refresh=True)
        assert discover.call_count == 2


@pytest.mark.parametrize(
    "code,unavailable",
    [
        (ApiErrorCode.RUNTIME_CONNECTOR_NOT_AVAILABLE, True),
        (ApiErrorCode.NO_PERMISSIONS, False),
    ],
)
def test_discovery_skips_only_connectors_unavailable_to_run(
    code: int, unavailable: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """Optional discovery must not abort an Agent without connector access."""
    error = FlowerError(code, "Connector is not available to this run.")
    stub = Mock()
    stub.CreateTask.side_effect = error
    runtime = AgentRuntime(
        stub=stub,
        run_id=123,
        task_id=789,
        start_run_request=StartRunRequest(),
        events=Mock(),
    )
    connectors = RuntimeAgentConnectors(runtime)
    if unavailable:
        assert connectors.tools(
            ["github", "web_search"]
        ) == connector_registry.get_connector_tools("web_search")
        assert any(
            record.levelno == ERROR
            and record.getMessage()
            == "Skipping tool discovery for unavailable connector github "
            "in run 123, task 789 (API error 3010)."
            for record in caplog.records
        )
    else:
        with pytest.raises(FlowerError) as raised:
            connectors.tools(["github"])
        assert raised.value is error
    stub.CreateTask.assert_called_once_with(
        CreateTaskRequest(type=TaskType.CONNECTOR, connector_ref="github")
    )


def test_discovery_skips_unavailable_connectors_through_http_retry() -> None:
    """Keep the Agent running when real transport rejects optional discovery."""
    requests: list[CreateTaskRequest] = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/runtime/create-task"
        requests.append(CreateTaskRequest.FromString(request.content))
        return httpx.Response(
            403,
            json={
                "code": ApiErrorCode.RUNTIME_CONNECTOR_NOT_AVAILABLE,
                "detail": "Connector is not available to this run.",
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as transport_client,
        patch(
            "flwr.supercore.protobuf.client.httpx.Client",
            return_value=transport_client,
        ),
        RuntimeHttpClient(
            "http://runtime.example",
            retry_invoker=make_simple_http_retry_invoker(),
        ) as client,
    ):
        runtime = AgentRuntime(
            stub=client,
            run_id=123,
            task_id=789,
            start_run_request=StartRunRequest(),
            events=Mock(),
        )
        assert RuntimeAgentConnectors(runtime).tools(
            ["github", "web_search", "slack"]
        ) == connector_registry.get_connector_tools("web_search")
        # Calling a connector still reports the authorization failure.
        with pytest.raises(FlowerError):
            runtime.create_connector_response(
                name="github__discover_tools", call_id="call-1", arguments={}
            )

    assert requests == [
        CreateTaskRequest(type=TaskType.CONNECTOR, connector_ref=ref)
        for ref in ("github", "slack", "github")
    ]
