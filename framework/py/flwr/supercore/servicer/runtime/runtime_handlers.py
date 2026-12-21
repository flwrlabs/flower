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
"""Shared Runtime API functions."""

# pylint: disable=unused-argument

from logging import DEBUG, ERROR
from typing import cast
from uuid import UUID

from flwr.app import Message
from flwr.common.constant import INT64_MAX_VALUE, Status
from flwr.common.serde import message_from_proto, message_to_proto
from flwr.proto.log_pb2 import (  # pylint: disable=E0611
    PushLogsRequest,
    PushLogsResponse,
)
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    AcquireTaskRequest,
    AcquireTaskResponse,
    ConnectorToolPermissions,
    CreateTaskRequest,
    CreateTaskResponse,
    DeleteFileRequest,
    DeleteFileResponse,
    GetCompactedContextsRequest,
    GetCompactedContextsResponse,
    GetConnectorToolPermissionsRequest,
    GetConnectorToolPermissionsResponse,
    GetFileRequest,
    GetFileResponse,
    GetSpaceEventsRequest,
    GetSpaceEventsResponse,
    ListFilesRequest,
    ListFilesResponse,
    PullTaskInputResponse,
    PullTaskMessageRequest,
    PullTaskMessageResponse,
    PushTaskEventsRequest,
    PushTaskEventsResponse,
    PushTaskMessageRequest,
    PushTaskMessageResponse,
    PutCompactedContextRequest,
    PutCompactedContextResponse,
    PutFileRequest,
    PutFileResponse,
    RecordTaskUsageRequest,
    RecordTaskUsageResponse,
    SendTaskHeartbeatRequest,
    SendTaskHeartbeatResponse,
)
from flwr.proto.space_pb2 import (  # pylint: disable=E0611
    GetSpaceItemsRequest,
    GetSpaceItemsResponse,
    SendSpaceItemRequest,
    SendSpaceItemResponse,
    SpaceParticipant,
)
from flwr.proto.task_pb2 import Task  # pylint: disable=E0611
from flwr.supercore import log
from flwr.supercore.constant import (
    MAX_SPACE_PAGE_SIZE,
    TASK_TYPE_TO_COMMAND,
    TASK_TYPES_ALLOWED_TO_CREATE_TASKS,
    TASK_TYPES_REQUIRING_CONNECTOR_REF,
    TASK_TYPES_REQUIRING_FAB_HASH,
    ConnectorToolGrantMode,
    SpaceItemType,
    TaskType,
)
from flwr.supercore.corestate import CoreState
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.json_message.connector_message import ConnectorRequest
from flwr.supercore.run import Run
from flwr.supercore.task_process.connector import registry as connector_registry


def get_task_run(state: CoreState, task: Task) -> Run:
    """Resolve the authenticated task's Run."""
    runs = state.get_run(run_ids=[task.run_id])
    if not runs:
        raise FlowerError(
            ApiErrorCode.RUN_ID_NOT_FOUND, f"Run {task.run_id} not found."
        )
    return runs[0]


def pull_connector_task_input(state: CoreState, task: Task) -> PullTaskInputResponse:
    """Activate a connector and return only the IDs used by its worker."""
    if not state.activate_task(task.task_id):
        raise FlowerError(
            ApiErrorCode.RUNTIME_TASK_START_FAILED,
            f"Failed to start task {task.task_id} of run {task.run_id}",
        )
    # The connector receives its request separately through PullTaskMessage.
    response = PullTaskInputResponse(task_id=task.task_id)
    response.run.run_id = task.run_id
    response.context.node_id = state.get_node_id()
    return response


def get_space_events(
    request: GetSpaceEventsRequest,
    state: CoreState,
    task: Task,
) -> GetSpaceEventsResponse:
    """Get locally stored events for a Space."""
    space_id = get_task_run(state, task).space_id
    if space_id is None:
        raise FlowerError(
            ApiErrorCode.RUNTIME_ENDPOINT_UNAVAILABLE,
            "This endpoint is only available to Space tasks.",
        )
    log(DEBUG, "Runtime.GetSpaceEvents")
    events = state.get_task_events(
        space_id=space_id,
        event_types=request.event_types or None,
        after_task_event_id=(
            request.after_event_id if request.HasField("after_event_id") else None
        ),
        before_task_event_id=(
            request.before_event_id if request.HasField("before_event_id") else None
        ),
        last_n=request.last_n or None,
    )
    return GetSpaceEventsResponse(events=events)


def authenticate_space_agent(
    state: CoreState, task: Task
) -> tuple[str, SpaceParticipant]:
    """Require the primary AgentApp task of a Run bound to a Space and agent."""
    run = get_task_run(state, task)
    if run.space_id is None or run.agent_id is None:
        raise FlowerError(
            ApiErrorCode.RUNTIME_ENDPOINT_UNAVAILABLE,
            "This endpoint requires a Run bound to a Space and an agent.",
        )
    if task.type != TaskType.AGENT_APP or task.task_id != run.primary_task_id:
        raise FlowerError(
            ApiErrorCode.RUNTIME_ENDPOINT_UNAVAILABLE,
            "Only the primary AgentApp task can access this endpoint.",
        )
    return run.space_id, SpaceParticipant(agent_id=str(run.agent_id))


def get_connector_tool_permissions(
    request: GetConnectorToolPermissionsRequest, state: CoreState, task: Task
) -> GetConnectorToolPermissionsResponse:
    """Read grants for the primary Space AgentApp's available connections."""
    _, participant = authenticate_space_agent(state, task)
    connector_ids = list(dict.fromkeys(request.connector_ids))
    permissions = state.get_connector_tool_permissions(
        connector_ids, agent_id=UUID(participant.agent_id)
    )
    # Keep request order while omitting unavailable IDs and repeated IDs.
    return GetConnectorToolPermissionsResponse(
        connector_permissions=[
            ConnectorToolPermissions(
                connector_id=connector_id,
                permissions=permissions[connector_id],
            )
            for connector_id in connector_ids
            if connector_id in permissions
        ],
    )


def get_space_items(
    request: GetSpaceItemsRequest, state: CoreState, task: Task
) -> GetSpaceItemsResponse:
    """Read items within the authenticated task's Space grant."""
    space_id, participant = authenticate_space_agent(state, task)
    limit = request.limit if request.HasField("limit") else MAX_SPACE_PAGE_SIZE
    if limit > MAX_SPACE_PAGE_SIZE:
        raise FlowerError(
            ApiErrorCode.INVALID_SPACE_REQUEST,
            f"limit must be at most {MAX_SPACE_PAGE_SIZE}.",
        )
    try:
        items = state.get_space_items(
            space_id,
            participant,
            limit=limit,
            before_id=request.before_id if request.HasField("before_id") else None,
            after_id=request.after_id if request.HasField("after_id") else None,
            unread_only=request.unread_only,
        )
    except ValueError as exc:
        raise FlowerError(ApiErrorCode.INVALID_SPACE_REQUEST, str(exc)) from exc
    if items is None:
        raise FlowerError(ApiErrorCode.SPACE_NOT_FOUND, "Space not found.")
    return GetSpaceItemsResponse(items=items)


def send_space_item(
    request: SendSpaceItemRequest, state: CoreState, task: Task
) -> SendSpaceItemResponse:
    """Publish a message item with the server-bound agent identity."""
    space_id, participant = authenticate_space_agent(state, task)
    try:
        item = state.store_space_item(
            space_id, SpaceItemType.MESSAGE, request.content, participant
        )
    except ValueError as exc:
        raise FlowerError(ApiErrorCode.INVALID_SPACE_REQUEST, str(exc)) from exc
    if item is None:
        raise FlowerError(ApiErrorCode.SPACE_NOT_FOUND, "Space participant not found.")
    return SendSpaceItemResponse(item=item)


def get_compacted_contexts(
    request: GetCompactedContextsRequest, state: CoreState, task: Task
) -> GetCompactedContextsResponse:
    """Get compacted contexts for the agent."""
    _, participant = authenticate_space_agent(state, task)
    limit = request.limit if request.HasField("limit") else 1
    if limit == 0:
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_COMPACTED_CONTEXT_REQUEST,
            "Limit must be positive.",
        )
    contexts = state.get_compacted_contexts(
        UUID(participant.agent_id),
        limit=limit,
        before_context_id=(
            request.before_context_id if request.HasField("before_context_id") else None
        ),
    )
    return GetCompactedContextsResponse(contexts=contexts)


def put_compacted_context(
    request: PutCompactedContextRequest, state: CoreState, task: Task
) -> PutCompactedContextResponse:
    """Store a compacted context for the agent."""
    _, participant = authenticate_space_agent(state, task)
    agent_id = participant.agent_id
    if not request.HasField("context") or not request.context.text:
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_COMPACTED_CONTEXT_REQUEST,
            "Compacted context text is required.",
        )
    context = request.context
    if context.agent_id and context.agent_id != agent_id:
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_COMPACTED_CONTEXT_REQUEST,
            "Compacted context agent does not match the authenticated task.",
        )
    try:
        state.store_compacted_context(
            UUID(agent_id),
            context.through_event_id,
            context.text,
            context.token_count,
        )
    except ValueError as exc:
        raise FlowerError(
            ApiErrorCode.RUNTIME_COMPACTED_CONTEXT_ALREADY_EXISTS,
            f"Compacted context already exists for agent {agent_id} "
            f"and event {context.through_event_id}.",
        ) from exc
    return PutCompactedContextResponse()


def acquire_task(request: AcquireTaskRequest, state: CoreState) -> AcquireTaskResponse:
    """Claim the oldest pending task matching the executor's available capacity."""
    log(DEBUG, "Runtime.AcquireTask")
    supported_types = set(request.supported_task_types)
    agentapp_fab_hashes = set(request.agentapp_fab_hashes)
    if not supported_types and not agentapp_fab_hashes:
        return AcquireTaskResponse()

    tasks = state.get_tasks(
        statuses=[Status.PENDING],
        # Skip empty connectors in one query before attempting individual claims.
        exclude_empty_connectors=TaskType.CONNECTOR in supported_types,
        order_by="pending_at",
        ascending=True,
    )
    for task in tasks:
        eligible = task.type in supported_types or task.fab_hash in agentapp_fab_hashes
        if eligible and (token := state.claim_task(task.task_id)):
            return AcquireTaskResponse(task=task, token=token)
    return AcquireTaskResponse()


def send_task_heartbeat(
    request: SendTaskHeartbeatRequest,
    state: CoreState,
    task: Task,
) -> SendTaskHeartbeatResponse:
    """Handle a heartbeat for a claimed task."""
    log(DEBUG, "Runtime.SendTaskHeartbeat")

    success = state.acknowledge_task_heartbeat(task.task_id)
    return SendTaskHeartbeatResponse(success=success)


def create_task(
    request: CreateTaskRequest,
    state: CoreState,
    task: Task,
) -> CreateTaskResponse:
    """Validate and create a child task within the authenticated Run."""
    run = get_task_run(state, task)
    log(DEBUG, "Runtime.CreateTask")
    _validate_create_task_request(request, task)
    connector_ref = request.connector_ref or None
    connector_id = None
    if request.type == TaskType.CONNECTOR:
        connector_ref, connector_id = _resolve_connector(request, state, run)
    created_task_id = state.create_task(
        task_type=request.type,
        run_id=run.run_id,
        space_id=run.space_id,
        fab_hash=request.fab_hash if request.HasField("fab_hash") else None,
        model_ref=request.model_ref if request.HasField("model_ref") else None,
        connector_ref=connector_ref,
        connector_id=connector_id,
        requesting_task_id=task.task_id,
    )
    if created_task_id is None:
        raise FlowerError(
            ApiErrorCode.RUNTIME_TASK_CREATION_FAILED, "Failed to create task"
        )
    return CreateTaskResponse(task_id=created_task_id)


def push_task_message(
    request: PushTaskMessageRequest,
    state: CoreState,
    task: Task,
) -> PushTaskMessageResponse:
    """Push a task message."""
    log(DEBUG, "Runtime.PushTaskMessage")

    if request.message.metadata.src_task_id != task.task_id:
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_TASK_MESSAGE,
            "`Message.metadata.src_task_id` does not match the authenticated task.",
        )

    message = message_from_proto(request.message)

    # Resolve the connection from the destination task in the authenticated run.
    destinations = state.get_tasks(
        task_ids=[request.message.metadata.dst_task_id], run_ids=[task.run_id]
    )
    if destinations and destinations[0].type == TaskType.CONNECTOR:
        _check_connector_tool(state, destinations[0], message)

    if not destinations or not state.store_task_message(message):
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_TASK_MESSAGE,
            "Task message could not be stored.",
        )

    return PushTaskMessageResponse(message_id=message.metadata.message_id)


def _check_connector_tool(
    state: CoreState, destination: Task, message: Message
) -> None:
    """Authorize the same request the connector worker will execute."""
    try:
        name = cast(str, ConnectorRequest.from_message(message).payload["name"])
    except ValueError as err:
        raise FlowerError(ApiErrorCode.RUNTIME_INVALID_TASK_MESSAGE, str(err)) from err

    # The AgentApp supplies the name. Runtime bound the connector at task creation.
    ref = destination.connector_ref
    if connector_registry.get_connector_ref(name) == ref:
        # Only account actions need grants. Built-ins and discovery have none.
        discovery = connector_registry.get_connector_discovery_tool(ref)
        if connector_registry.has_builtin_connector(ref) or name == discovery:
            return

        # Look up the grant for the exact provider action the worker would execute.
        if action := connector_registry.get_connector_action_name(name, ref):
            grants = state.get_connector_tool_permissions([destination.connector_id])
            mode = grants.get(destination.connector_id, {}).get(action)
            if mode == ConnectorToolGrantMode.ALLOW_ALWAYS:
                return
    detail = f"Tool {name!r} is not allowed on this connection."
    raise FlowerError(
        ApiErrorCode.RUNTIME_CONNECTOR_TOOL_NOT_ALLOWED, detail, public_details=detail
    )


def push_task_events(
    request: PushTaskEventsRequest,
    state: CoreState,
    task: Task,
) -> PushTaskEventsResponse:
    """Push task events."""
    log(DEBUG, "Runtime.PushTaskEvents")

    if not request.events:
        return PushTaskEventsResponse()

    for event in request.events:
        event.run_id = task.run_id
        event.task_id = task.task_id

    if not state.store_task_events(request.events):
        log(
            ERROR,
            "Task events could not be stored for task %d of run %d.",
            task.task_id,
            task.run_id,
        )

    return PushTaskEventsResponse()


def record_task_usage(
    request: RecordTaskUsageRequest,
    state: CoreState,
    task: Task,
) -> RecordTaskUsageResponse:
    """Record task usage."""
    log(DEBUG, "Runtime.RecordTaskUsage")

    state.add_task_usage(task.task_id, request.task_usage)
    return RecordTaskUsageResponse()


def pull_task_message(
    request: PullTaskMessageRequest,
    state: CoreState,
    task: Task,
) -> PullTaskMessageResponse:
    """Pull task messages."""
    log(DEBUG, "Runtime.PullTaskMessage")

    limit = request.limit if request.HasField("limit") else None
    src_task_ids = [request.src_task_id] if request.HasField("src_task_id") else None
    messages = state.get_task_message(
        dst_task_ids=[task.task_id],
        src_task_ids=src_task_ids,
        limit=limit,
        order_by="created_at",
    )
    return PullTaskMessageResponse(
        messages=[message_to_proto(message) for message in messages]
    )


def push_logs(
    request: PushLogsRequest,
    state: CoreState,
    task: Task,
) -> PushLogsResponse:
    """Push logs."""
    log(DEBUG, "Runtime.PushLogs")
    # Add logs to LinkState
    merged_logs = "".join(request.logs)
    state.add_task_log(task.task_id, merged_logs)
    return PushLogsResponse()


def put_file(request: PutFileRequest, state: CoreState, task: Task) -> PutFileResponse:
    """Store a file in the authenticated task's agent scope."""
    scope = _file_scope(state, task)
    log(DEBUG, "Runtime.PutFile")
    if not request.key.strip():
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_FILE_KEY,
            "File key must not be empty or whitespace-only.",
        )
    revision = state.put_file(
        scope=scope,
        key=request.key,
        data=request.data,
        expected_revision=(
            request.expected_revision if request.HasField("expected_revision") else None
        ),
    )
    return PutFileResponse(revision=revision)


def get_file(request: GetFileRequest, state: CoreState, task: Task) -> GetFileResponse:
    """Get a file from the authenticated task's agent scope."""
    scope = _file_scope(state, task)
    log(DEBUG, "Runtime.GetFile")
    return GetFileResponse(file=state.get_file(scope=scope, key=request.key))


def list_files(
    request: ListFilesRequest, state: CoreState, task: Task
) -> ListFilesResponse:
    """List file metadata in the authenticated task's agent scope.

    When a limit is set, fetch one extra entry to check for another page.
    Return the last included key as the cursor only if more files remain.
    """
    scope = _file_scope(state, task)
    log(DEBUG, "Runtime.ListFiles")
    limit = request.limit if request.HasField("limit") else None
    files = state.list_files(
        scope=scope,
        prefix=request.prefix,
        start_after=request.start_after,
        limit=limit + 1 if limit else limit,
    )
    return ListFilesResponse(
        files=files[:limit],
        next_start_after=files[limit - 1].key if limit and len(files) > limit else "",
    )


def delete_file(
    request: DeleteFileRequest, state: CoreState, task: Task
) -> DeleteFileResponse:
    """Delete a file in the authenticated task's agent scope."""
    scope = _file_scope(state, task)
    log(DEBUG, "Runtime.DeleteFile")
    state.delete_file(
        scope=scope,
        key=request.key,
        expected_revision=request.expected_revision,
    )
    return DeleteFileResponse()


def _file_scope(state: CoreState, task: Task) -> str:
    """Return the file namespace for the authenticated task's agent."""
    run = get_task_run(state, task)
    if run.agent_id is None:
        raise FlowerError(
            ApiErrorCode.RUNTIME_ENDPOINT_UNAVAILABLE,
            "This endpoint requires a Run bound to an agent.",
        )
    return f"agent-{run.agent_id}"


def _validate_create_task_request(
    request: CreateTaskRequest,
    requesting_task: Task,
) -> None:
    """Validate the task creation request."""
    connector_ref = request.connector_ref
    if requesting_task.type not in TASK_TYPES_ALLOWED_TO_CREATE_TASKS:
        raise FlowerError(
            ApiErrorCode.RUNTIME_TASK_CREATION_NOT_ALLOWED,
            f"Task type '{requesting_task.type}' is not allowed to create tasks.",
        )

    if request.type not in TASK_TYPE_TO_COMMAND:
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_TASK_CREATION_REQUEST,
            f"Invalid task type: {request.type}",
        )

    if request.type in TASK_TYPES_REQUIRING_FAB_HASH and not request.fab_hash:
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_TASK_CREATION_REQUEST,
            f"Task type '{request.type}' requires fab_hash.",
        )

    if request.HasField("connector_id") and (
        request.type != TaskType.CONNECTOR
        or not 0 < request.connector_id <= INT64_MAX_VALUE
    ):
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_TASK_CREATION_REQUEST,
            "connector_id must be a positive signed 64-bit ID for a connector task.",
        )

    if (
        request.type in TASK_TYPES_REQUIRING_CONNECTOR_REF
        and not connector_ref
        and not request.HasField("connector_id")
    ):
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_TASK_CREATION_REQUEST,
            f"Task type '{request.type}' requires connector_ref.",
        )

    if request.type == TaskType.CONNECTOR and connector_ref:
        try:
            connector_registry.get_connector_tools(connector_ref)
        except ValueError as err:
            raise FlowerError(ApiErrorCode.CONNECTOR_NOT_FOUND, str(err)) from err


def _resolve_connector(
    request: CreateTaskRequest,
    state: CoreState,
    run: Run,
) -> tuple[str, int | None]:
    """Select one connector from the connections authorized for this run."""
    connector_ref = request.connector_ref
    connector_id = request.connector_id if request.HasField("connector_id") else None
    if connector_id is None and connector_registry.has_builtin_connector(connector_ref):
        return connector_ref, None

    # Read live agent connections or the legacy run's explicit grants.
    if run.agent_id is not None:
        connectors = state.get_agent_connectors(run.agent_id)
    else:
        connectors = [
            connector
            for bound_id in state.get_run_connector_ids(run.run_id)
            if (connector := state.get_connector_by_id(bound_id)) is not None
            and connector.agent_id is None
        ]
    connectors = [
        item
        for item in connectors
        if (connector_id is None or item.connector_id == connector_id)
        and (not connector_ref or item.connector_ref == connector_ref)
    ]
    # A provider alone must not silently select among multiple accounts.
    if len(connectors) != 1:
        raise FlowerError(
            ApiErrorCode.RUNTIME_CONNECTOR_NOT_AVAILABLE,
            "Connector is not available to this run.",
        )
    connector = connectors[0]
    return connector.connector_ref, connector.connector_id
