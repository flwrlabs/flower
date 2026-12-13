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
"""SuperNode Runtime API functions."""

# pylint: disable=unused-argument

from logging import DEBUG, ERROR

from flwr.common.constant import Status
from flwr.common.serde import (
    context_from_proto,
    context_to_proto,
    fab_to_proto,
    message_from_proto,
    message_to_proto,
    run_to_proto,
)
from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    StartAutomationRequest,
    StartAutomationResponse,
)
from flwr.proto.message_pb2 import (  # pylint: disable=E0611
    ConfirmMessageReceivedRequest,
    ConfirmMessageReceivedResponse,
    PullObjectRequest,
    PullObjectResponse,
    PushObjectRequest,
    PushObjectResponse,
)
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    AcquireTaskRequest,
    AcquireTaskResponse,
    CreateTaskRequest,
    CreateTaskResponse,
    GetConnectorRequest,
    GetConnectorResponse,
    GetNodesRequest,
    GetNodesResponse,
    GetRunSeriesEventsRequest,
    GetRunSeriesEventsResponse,
    ListAgentConnectorsRequest,
    ListAgentConnectorsResponse,
    PullAppMessagesRequest,
    PullAppMessagesResponse,
    PullTaskInputRequest,
    PullTaskInputResponse,
    PushAppMessagesRequest,
    PushAppMessagesResponse,
    PushTaskOutputRequest,
    PushTaskOutputResponse,
)
from flwr.proto.task_pb2 import Task  # pylint: disable=E0611
from flwr.supercore import log
from flwr.supercore.constant import TaskType
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.object_store import NoObjectInStoreError
from flwr.supercore.servicer.runtime import runtime_handlers as core_runtime_handlers
from flwr.supernode.nodestate import NodeState

from .datasets import dataset_credentials


def create_task(
    request: CreateTaskRequest, state: NodeState, task: Task
) -> CreateTaskResponse:
    """Allow a running ClientApp to request a site-managed connector task."""
    # On an opted-in node a ClientApp must not dispatch a different tool
    # (for example a filesystem connector) with the connector's privileges.
    if state.dataset_config is None or task.type != TaskType.CLIENT_APP:
        if request.type == TaskType.CONNECTOR and request.connector_ref == "dataset":
            raise FlowerError(
                ApiErrorCode.RUNTIME_CONNECTOR_NOT_AVAILABLE,
                "Dataset connector unavailable.",
            )
        return core_runtime_handlers.create_task(request, state, task)

    # This route selects only the connector. Check the actual input at credential
    # release, using the authenticated sender of the connector request.
    if task.status.status != Status.RUNNING or request != CreateTaskRequest(
        type=TaskType.CONNECTOR, connector_ref="dataset"
    ):
        raise FlowerError(
            ApiErrorCode.RUNTIME_CONNECTOR_NOT_AVAILABLE,
            "Dataset connector unavailable.",
        )
    task_id = state.create_task(
        task_type=TaskType.CONNECTOR,
        run_id=task.run_id,
        space_id=None,
        connector_ref="dataset",
        requesting_task_id=task.task_id,
    )
    if task_id is None:
        raise FlowerError(
            ApiErrorCode.RUNTIME_TASK_CREATION_FAILED, "Failed to create task."
        )
    return CreateTaskResponse(task_id=task_id)


def acquire_task(request: AcquireTaskRequest, state: NodeState) -> AcquireTaskResponse:
    """Acquire an eligible pending task."""
    return core_runtime_handlers.acquire_task(request, state)


def pull_task_input(
    request: PullTaskInputRequest,
    state: NodeState,
    task: Task,
) -> PullTaskInputResponse:
    """Pull Message, Context, and Run."""
    log(DEBUG, "Runtime.PullTaskInput")

    run_id = task.run_id

    # Retrieve run, context, and FAB for this run
    run = core_runtime_handlers.get_task_run(state, task)
    # A connector only needs routing identity. Keep App code and state private.
    if task.type == TaskType.CONNECTOR and task.connector_ref == "dataset":
        if not state.activate_task(task_id=task.task_id):
            raise FlowerError(
                ApiErrorCode.RUNTIME_TASK_START_FAILED, "Failed to start task."
            )
        response = PullTaskInputResponse(
            task_id=task.task_id, connector_ref=task.connector_ref
        )
        response.run.run_id = run_id
        response.context.node_id = state.get_node_id()
        return response
    series_context = state.get_run_series_context(run.series_id)
    if series_context is None:
        raise FlowerError(
            ApiErrorCode.RUNTIME_RUN_SERIES_CONTEXT_NOT_FOUND,
            f"Context for RunSeries {run.series_id} not found in NodeState.",
        )

    # Retrieve FAB from NodeState
    if fab := state.get_fab(run.fab_hash):
        log(
            DEBUG,
            "Retrieved FAB: hash=%s, content_len=%d, verifications=%s",
            run.fab_hash,
            len(fab.content),
            fab.verifications,
        )
    else:
        raise FlowerError(
            ApiErrorCode.RUNTIME_FAB_NOT_FOUND,
            f"FAB with hash {run.fab_hash} not found in NodeState.",
        )

    # Activate task
    if state.activate_task(task_id=task.task_id):
        log(DEBUG, "Started task %d of run %s", task.task_id, run_id)
        return PullTaskInputResponse(
            context=context_to_proto(series_context),
            run=run_to_proto(run),
            fab=fab_to_proto(fab),
            task_id=task.task_id,
        )

    log(ERROR, "Failed to start task %d of run %s", task.task_id, run_id)
    raise FlowerError(
        ApiErrorCode.RUNTIME_TASK_START_FAILED,
        "Failed to start task.",
    )


def push_task_output(
    request: PushTaskOutputRequest,
    state: NodeState,
    task: Task,
) -> PushTaskOutputResponse:
    """Push Message and Context."""
    log(DEBUG, "Runtime.PushTaskOutput")

    run_id = task.run_id

    # Flag task as finished
    if state.finish_task(
        task_id=task.task_id,
        sub_status=request.sub_status,
        details=request.details,
    ):
        log(DEBUG, "Finished task %d of run %s", task.task_id, run_id)
        # Save the context to the state
        if task.type != TaskType.CONNECTOR and request.HasField("context"):
            runs = state.get_run(run_ids=[run_id])
            if runs:
                state.set_run_series_context(
                    runs[0].series_id,
                    context_from_proto(request.context),
                )
    else:
        log(ERROR, "Failed to finish task %d of run %s", task.task_id, run_id)

    return PushTaskOutputResponse()


def pull_messages(
    request: PullAppMessagesRequest,
    state: NodeState,
    task: Task,
) -> PullAppMessagesResponse:
    """Pull messages for ClientApp; currently returns at most one message."""
    log(DEBUG, "Runtime.PullMessages")

    run_id = task.run_id

    # Retrieve message for this run
    messages = state.get_messages(
        dst_node_id=state.get_node_id(),
        run_id=run_id,
        reply_to_message_ids=(
            request.reply_to_message_ids.vals
            if request.HasField("reply_to_message_ids")
            else None
        ),
        limit=1,
    )
    if not messages:
        return PullAppMessagesResponse()
    message = messages[0]

    # Record message processing start time
    state.record_message_processing_start(message_id=message.metadata.message_id)

    # Retrieve the object tree for the message
    try:
        object_tree = state.object_store.get_object_tree(message.metadata.message_id)
    except NoObjectInStoreError:
        state.cancel_messages(message_ids=[message.metadata.message_id])
        return PullAppMessagesResponse()

    return PullAppMessagesResponse(
        messages_list=[message_to_proto(message)],
        message_object_trees=[object_tree],
    )


def push_messages(
    request: PushAppMessagesRequest,
    state: NodeState,
    task: Task,
) -> PushAppMessagesResponse:
    """Push messages for ClientApp; currently accepts exactly one message."""
    log(DEBUG, "Runtime.PushMessages")

    run_id = task.run_id

    if len(request.messages_list) != 1 or len(request.message_object_trees) != 1:
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_MESSAGE_COUNT,
            "Runtime.PushMessages expects exactly one message and one object tree.",
        )

    if run_id != request.messages_list[0].metadata.run_id:
        raise FlowerError(
            ApiErrorCode.RUNTIME_MESSAGE_RUN_ID_MISMATCH,
            "Run ID in message does not match authenticated task's run ID.",
        )

    message = message_from_proto(request.messages_list[0])
    if message.metadata.src_node_id != state.get_node_id():
        raise FlowerError(
            ApiErrorCode.RUNTIME_UNEXPECTED_NODE_ID, "Unexpected source node ID."
        )

    # Save the message to the state and preregister its objects
    session_id = state.start_session(run_id)
    stored, objects_to_push = state.store_message_and_object_tree(
        message, request.message_object_trees[0], session_id
    )
    if stored and message.metadata.reply_to_message_id:
        state.record_message_processing_end(
            message_id=message.metadata.reply_to_message_id
        )

    return PushAppMessagesResponse(
        message_ids=[message.metadata.message_id if stored else ""],
        objects_to_push=objects_to_push,
        session_id=session_id,
    )


def get_nodes(
    request: GetNodesRequest, state: NodeState, task: Task
) -> GetNodesResponse:
    """Reject requests for nodes from ClientApp tasks."""
    log(DEBUG, "Runtime.GetNodes")
    raise FlowerError(
        ApiErrorCode.RUNTIME_ENDPOINT_UNAVAILABLE,
        "This endpoint is only available to ServerApp tasks.",
    )


def get_run_series_events(
    request: GetRunSeriesEventsRequest,
    state: NodeState,
    task: Task,
) -> GetRunSeriesEventsResponse:
    """Get locally available AgentApp events from the authenticated run series."""
    log(DEBUG, "Runtime.GetRunSeriesEvents")
    run = core_runtime_handlers.get_task_run(state, task)
    agent_task_ids = []
    for candidate in state.get_tasks():
        if candidate.type != TaskType.AGENT_APP:
            continue
        candidate_runs = state.get_run(run_ids=[candidate.run_id])
        if candidate_runs and candidate_runs[0].series_id == run.series_id:
            agent_task_ids.append(candidate.task_id)

    events = state.get_task_events(
        task_ids=agent_task_ids,
        event_types=request.event_types or None,
        after_task_event_id=(
            request.after_event_id if request.HasField("after_event_id") else None
        ),
        before_task_event_id=(
            request.before_event_id if request.HasField("before_event_id") else None
        ),
        last_n=request.last_n or None,
    )
    return GetRunSeriesEventsResponse(events=events)


def start_automation(
    request: StartAutomationRequest,
    state: NodeState,
    task: Task,
) -> StartAutomationResponse:
    """Reject automation requests from ClientApp tasks."""
    log(DEBUG, "Runtime.StartAutomation")
    raise FlowerError(
        ApiErrorCode.RUNTIME_AUTOMATION_CREATION_NOT_ALLOWED,
        "Only Space AgentApps can create automations.",
    )


def list_agent_connectors(
    request: ListAgentConnectorsRequest, state: NodeState, task: Task
) -> ListAgentConnectorsResponse:
    """Reject connection discovery outside the agent's SuperLink."""
    raise FlowerError(
        ApiErrorCode.RUNTIME_ENDPOINT_UNAVAILABLE,
        "Agent connectors are only available on SuperLink.",
    )


def get_connector(
    request: GetConnectorRequest,
    state: NodeState,
    task: Task,
) -> GetConnectorResponse:
    """Release a single binding only to the authenticated dataset connector."""
    if task.connector_ref == "dataset" or request.HasField("dataset_input"):
        return dataset_credentials(request, state, task)
    log(DEBUG, "Runtime.GetConnector")
    raise FlowerError(
        ApiErrorCode.RUNTIME_CONNECTOR_CREDENTIALS_NOT_AVAILABLE,
        "Connector credentials are not available to this task.",
    )


def push_object(
    request: PushObjectRequest,
    state: NodeState,
    task: Task,
) -> PushObjectResponse:
    """Push an object to the ObjectStore."""
    log(DEBUG, "Runtime.PushObject")

    # Insert in state
    stored = state.store_object(
        task.run_id,
        request.session_id,
        request.object_id,
        request.object_content,
    )

    return PushObjectResponse(stored=stored)


def pull_object(
    request: PullObjectRequest,
    state: NodeState,
    task: Task,
) -> PullObjectResponse:
    """Pull an object from the ObjectStore."""
    log(DEBUG, "Runtime.PullObject")

    # Fetch from state
    content = state.get_object(task.run_id, request.object_id)
    if content is not None:
        object_available = content != b""
        return PullObjectResponse(
            object_found=True,
            object_available=object_available,
            object_content=content,
        )
    return PullObjectResponse(object_found=False, object_available=False)


def confirm_message_received(
    request: ConfirmMessageReceivedRequest,
    state: NodeState,
    task: Task,
) -> ConfirmMessageReceivedResponse:
    """Confirm message received."""
    log(DEBUG, "Runtime.ConfirmMessageReceived")

    state.acknowledge_messages([request.message_object_id])

    return ConfirmMessageReceivedResponse()
