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
"""SuperLink Runtime API functions."""

# pylint: disable=unused-argument

from datetime import UTC, datetime, timedelta
from itertools import chain
from logging import DEBUG, ERROR, INFO
from uuid import UUID

from flwr.common.constant import SUPERLINK_NODE_ID
from flwr.common.serde import (
    context_from_proto,
    context_to_proto,
    fab_to_proto,
    message_from_proto,
    message_to_proto,
    run_to_proto,
)
from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    Connector,
    StartAutomationRequest,
    StartAutomationResponse,
    StartRunRequest,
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
from flwr.server.superlink.linkstate import LinkState
from flwr.server.superlink.linkstate.utils import create_run_context
from flwr.supercore import log
from flwr.supercore.auth.typing import AuthenticatedUser
from flwr.supercore.constant import AUTOMATION_BATCH_LIMIT, TaskType
from flwr.supercore.date import now
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.object_store import NoObjectInStoreError
from flwr.supercore.servicer.runtime import runtime_handlers as core_runtime_handlers
from flwr.supercore.task_process.connector import registry as connector_registry
from flwr.supercore.task_process.connector.json_utils import connector_display_name
from flwr.supercore.task_process.connector.oauth import OAuthFlow
from flwr.supercore.utils import strict_json_dumps, strict_json_loads_object
from flwr.superlink.servicer.control.control_handlers import (
    process_due_automations,
    process_pending_agent_runs,
)
from flwr.superlink.servicer.control.control_handlers import (
    start_automation as start_control_automation,
)


def get_run_series_events(
    request: GetRunSeriesEventsRequest,
    state: LinkState,
    task: Task,
) -> GetRunSeriesEventsResponse:
    """Get events from all runs in the authenticated task's series."""
    log(DEBUG, "Runtime.GetRunSeriesEvents")
    run = state.get_run(run_ids=[task.run_id])[0]
    series = state.get_run_series(series_ids=[run.series_id])[0]
    series_runs = state.get_run(run_ids=series.run_ids)
    primary_task_ids = [
        run.primary_task_id for run in series_runs if run.primary_task_id is not None
    ]
    events = state.get_task_events(
        task_ids=primary_task_ids,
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


def acquire_task(request: AcquireTaskRequest, state: LinkState) -> AcquireTaskResponse:
    """Process automations and pending agent Runs, then claim queued work."""
    process_due_automations(state, limit=AUTOMATION_BATCH_LIMIT)
    process_pending_agent_runs(state)
    return core_runtime_handlers.acquire_task(request, state)


def get_nodes(
    request: GetNodesRequest,
    state: LinkState,
    task: Task,
) -> GetNodesResponse:
    """Get available nodes."""
    log(DEBUG, "Runtime.GetNodes")
    run_id = task.run_id
    all_ids: set[int] = state.get_nodes(run_id)
    return GetNodesResponse(nodes=state.get_node_info(node_ids=list(all_ids)))


def push_messages(
    request: PushAppMessagesRequest,
    state: LinkState,
    task: Task,
) -> PushAppMessagesResponse:
    """Push a set of Messages."""
    log(DEBUG, "Runtime.PushMessages")
    run_id = task.run_id

    if not request.messages_list:
        return PushAppMessagesResponse()
    if len(request.messages_list) != len(request.message_object_trees):
        raise FlowerError(
            ApiErrorCode.RUNTIME_INVALID_MESSAGE_COUNT,
            "Expected one object tree per message.",
        )
    session_id = state.start_session(run_id)
    message_ids: list[str] = []
    missing_objects_lists: list[list[str]] = []
    for message_proto, object_tree in zip(
        request.messages_list, request.message_object_trees, strict=True
    ):
        message = message_from_proto(message_proto=message_proto)
        if message.metadata.src_node_id != SUPERLINK_NODE_ID:
            raise FlowerError(
                ApiErrorCode.RUNTIME_AUTHENTICATION_FAILED,
                "PushMessages: `Message.metadata.src_node_id` must be the SuperLink "
                "node ID",
            )
        if run_id != message.metadata.run_id:
            raise FlowerError(
                ApiErrorCode.RUNTIME_AUTHENTICATION_FAILED,
                "PushMessages: `Message.metadata` has mismatched `run_id`",
            )
        stored, missing_objects = state.store_message_and_object_tree(
            message, object_tree, session_id
        )
        if stored:
            message_ids.append(message.metadata.message_id)
            missing_objects_lists.append(missing_objects)
        else:
            message_ids.append("")

    objects_to_push = list(dict.fromkeys(chain(*missing_objects_lists)))
    return PushAppMessagesResponse(
        message_ids=message_ids,
        objects_to_push=objects_to_push,
        session_id=session_id,
    )


def pull_messages(  # pylint: disable=R0914
    request: PullAppMessagesRequest,
    state: LinkState,
    task: Task,
) -> PullAppMessagesResponse:
    """Pull a set of Messages."""
    log(DEBUG, "Runtime.PullMessages")
    run_id = task.run_id
    messages = state.get_messages(
        dst_node_id=SUPERLINK_NODE_ID,
        run_id=run_id,
        reply_to_message_ids=(
            request.reply_to_message_ids.vals
            if request.HasField("reply_to_message_ids")
            else None
        ),
    )

    store = state.object_store
    messages_list = []
    trees = []
    while messages:
        msg = messages.pop(0)
        if run_id != msg.metadata.run_id:
            raise FlowerError(
                ApiErrorCode.RUNTIME_AUTHENTICATION_FAILED,
                "PullMessages: `message.metadata` has mismatched `run_id`",
            )

        try:
            msg_object_id = msg.metadata.message_id
            obj_tree = store.get_object_tree(msg_object_id)
            messages_list.append(message_to_proto(msg))
            trees.append(obj_tree)
        except NoObjectInStoreError as err:
            log(ERROR, err.message)
            state.cancel_messages(message_ids=[msg_object_id])

    return PullAppMessagesResponse(
        messages_list=messages_list, message_object_trees=trees
    )


def list_agent_connectors(
    request: ListAgentConnectorsRequest, state: LinkState, task: Task
) -> ListAgentConnectorsResponse:
    """Return connection metadata for the primary Space AgentApp."""
    _, participant = core_runtime_handlers.authenticate_space_agent(state, task)
    connectors = []
    for connector in state.get_agent_connectors(UUID(participant.agent_id)):
        flow = connector_registry.OAUTH_FLOWS.get(connector.connector_ref)
        connectors.append(
            Connector(
                connector_id=connector.connector_id,
                connector_ref=connector.connector_ref,
                display_name=connector_display_name(
                    connector.config_json,
                    flow.display_name if flow is not None else connector.connector_ref,
                ),
                description=flow.description if flow is not None else "",
                connected=True,
            )
        )
    return ListAgentConnectorsResponse(connectors=connectors)


def get_connector(
    request: GetConnectorRequest,
    state: LinkState,
    task: Task,
) -> GetConnectorResponse:
    """Return credentials authorized for the authenticated connector task."""
    log(DEBUG, "Runtime.GetConnector")
    if task.type != TaskType.CONNECTOR or not task.connector_id:
        raise FlowerError(
            ApiErrorCode.RUNTIME_CONNECTOR_CREDENTIALS_NOT_AVAILABLE,
            "Connector credentials are not available to this task.",
        )

    runs = state.get_run(run_ids=[task.run_id])
    run = runs[0] if runs else None
    if run is None:
        raise FlowerError(ApiErrorCode.CONNECTOR_NOT_FOUND, "Connector not found.")

    connector = state.get_connector_by_id(task.connector_id)
    if connector is None or connector.connector_ref != task.connector_ref:
        raise FlowerError(ApiErrorCode.CONNECTOR_NOT_FOUND, "Connector not found.")
    if run.agent_id is not None:
        authorized = connector.agent_id == run.agent_id
    else:
        authorized = (
            bool(run.federation_id)
            and connector.federation_id == run.federation_id
            and connector.agent_id is None
            and task.connector_id in state.get_run_connector_ids(task.run_id)
        )
    if not authorized:
        raise FlowerError(ApiErrorCode.CONNECTOR_NOT_FOUND, "Connector not found.")

    credentials_json = connector.credentials_json
    try:
        credentials = strict_json_loads_object(credentials_json)
        if OAuthFlow.credentials_need_refresh(credentials):

            def refresh() -> str:
                flow = connector_registry.get_oauth_flow(connector.connector_ref)
                return strict_json_dumps(
                    flow.refresh_credentials(credentials), compact=True
                )

            stored_credentials = state.update_connector_credentials(
                connector.connector_id, credentials_json, refresh
            )
            if stored_credentials is None:
                raise ValueError("Connector no longer exists.")
            credentials = strict_json_loads_object(stored_credentials)
        credentials.pop("refresh_token", None)
        credentials_json = strict_json_dumps(credentials, compact=True)
    except Exception:  # pylint: disable=broad-exception-caught
        raise FlowerError(
            ApiErrorCode.CONNECTOR_FAILURE,
            "Connector credentials could not be refreshed.",
        ) from None

    return GetConnectorResponse(
        connector_id=connector.connector_id,
        connector_ref=connector.connector_ref,
        credentials_json=credentials_json,
        config_json=connector.config_json,
    )


def pull_task_input(
    request: PullTaskInputRequest,
    state: LinkState,
    task: Task,
) -> PullTaskInputResponse:
    """Pull ServerApp process inputs."""
    log(DEBUG, "Runtime.PullTaskInput")
    run_id = task.run_id

    runs = state.get_run(run_ids=[run_id])
    run = runs[0] if runs else None
    fab = state.get_fab(run.fab_hash) if run and run.fab_hash else None
    agent = (
        state.get_agent(run.flwr_aid, run.agent_id)
        if run and run.agent_id is not None
        else None
    )
    context = None
    if run:
        if not run.federation_id:
            context = create_run_context(run_id)
        elif run.series_id:
            context = state.get_run_series_context(run.series_id)
    agent_available = run is not None and (run.agent_id is None or agent is not None)
    if (
        run
        and fab
        and context
        and agent_available
        and state.activate_task(task.task_id)
    ):
        log(INFO, "Started task %d of run %d", task.task_id, run_id)
        return PullTaskInputResponse(
            context=context_to_proto(context),
            run=run_to_proto(run),
            fab=fab_to_proto(fab),
            federation_config=(
                state.get_federation_config(run_id) if run.federation_id else None
            ),
            task_id=task.task_id,
            agent=agent,
        )

    raise FlowerError(
        ApiErrorCode.RUNTIME_TASK_START_FAILED,
        f"Failed to start task {task.task_id} of run {run_id}",
    )


def push_task_output(
    request: PushTaskOutputRequest,
    state: LinkState,
    task: Task,
) -> PushTaskOutputResponse:
    """Push ServerApp process outputs."""
    log(DEBUG, "Runtime.PushTaskOutput")
    run_id = task.run_id

    if request.HasField("clientapp_runtime"):
        state.add_clientapp_runtime(run_id, request.clientapp_runtime)

    if state.finish_task(
        task.task_id, sub_status=request.sub_status, details=request.details
    ):
        log(INFO, "Finished task %d of run %d", task.task_id, run_id)
        if request.HasField("context"):
            runs = state.get_run(run_ids=[run_id])
            run = runs[0] if runs else None
            if run and run.series_id and run.primary_task_id == task.task_id:
                state.set_run_series_context(
                    run.series_id, context_from_proto(request.context)
                )
    else:
        log(ERROR, "Failed to finish task %d of run %s", task.task_id, run_id)
    return PushTaskOutputResponse()


def _resolve_agent_automation_schedule(
    request: StartAutomationRequest,
) -> tuple[str, int | None, int | None]:
    """Validate and normalize an agent automation's schedule."""
    # shortcut: Legacy Control creation uses the same rules until it is retired.
    try:
        start_at = (
            datetime.fromisoformat(request.start_at)
            if request.HasField("start_at")
            else now()
        )
        if start_at.tzinfo is None:
            raise ValueError("Timezone is required.")
    except ValueError as exc:
        raise FlowerError(
            ApiErrorCode.INVALID_AUTOMATION_REQUEST,
            f"Invalid automation start_at value: {request.start_at}",
            public_details=(
                "The automation start_at value must be a valid ISO 8601 "
                "timestamp with a timezone."
            ),
        ) from exc

    fixed_interval = (
        request.fixed_interval if request.HasField("fixed_interval") else None
    )
    max_runs = (
        request.max_runs
        if request.HasField("max_runs")
        else 1 if fixed_interval is None else None
    )
    if max_runs is not None and max_runs < 1:
        error = "`max_runs` must be greater than zero."
    elif fixed_interval is not None and fixed_interval < 1:
        error = "`fixed_interval` must be greater than zero."
    elif fixed_interval is not None and fixed_interval >= 2**63:
        error = "`fixed_interval` must be less than 2**63."
    elif fixed_interval is None and (max_runs is None or max_runs > 1):
        error = "`fixed_interval` is required for automations with multiple runs."
    else:
        error = None
    if error is not None:
        raise FlowerError(
            ApiErrorCode.INVALID_AUTOMATION_REQUEST,
            error,
            public_details=error,
        )

    if max_runs == 1:
        fixed_interval = None
    try:
        start_at = start_at.astimezone(UTC)
        if fixed_interval is not None:
            occurrences = max_runs - 1 if max_runs is not None else 1
            _ = start_at + timedelta(seconds=fixed_interval * occurrences)
    except OverflowError as exc:
        # Explain the date limit and how to repair an intended ongoing schedule.
        error = (
            "The automation start time or recurrence exceeds the supported UTC "
            "date range (years 1 through 9999). `fixed_interval` is measured in "
            "seconds. For a finite schedule, the last run is "
            "`start_at + fixed_interval * (max_runs - 1)`. If the user requested "
            "ongoing recurrence, omit `max_runs` instead of using a large number "
            "to mean forever, then retry. If the user explicitly requested a "
            "finite schedule that cannot fit, ask them to revise it."
        )
        raise FlowerError(
            ApiErrorCode.INVALID_AUTOMATION_REQUEST, error, public_details=error
        ) from exc
    return start_at.isoformat(), fixed_interval, max_runs


def start_automation(
    request: StartAutomationRequest,
    state: LinkState,
    task: Task,
) -> StartAutomationResponse:
    """Start an automation."""
    if task.type not in (TaskType.AGENT_APP, TaskType.SERVER_APP):
        raise FlowerError(
            ApiErrorCode.RUNTIME_AUTOMATION_CREATION_NOT_ALLOWED,
            "Only AgentApp and ServerApp tasks can create automations.",
        )

    run = state.get_run(run_ids=[task.run_id])[0]
    request.title = request.title.strip()
    if not request.title:
        raise FlowerError(
            ApiErrorCode.INVALID_AUTOMATION_REQUEST,
            "Automation title must be nonempty.",
            public_details="The automation title must be nonempty.",
        )
    if run.space_id is not None:
        if task.type != TaskType.AGENT_APP or run.agent_id is None:
            raise FlowerError(
                ApiErrorCode.RUNTIME_AUTOMATION_CREATION_NOT_ALLOWED,
                "Only Space AgentApps can create agent automations.",
            )
        prompt = request.start_run_request.user_prompt.strip()
        if not prompt:
            raise FlowerError(
                ApiErrorCode.INVALID_AUTOMATION_REQUEST,
                "Agent automation prompt must be nonempty.",
                public_details="The automation prompt must be nonempty.",
            )
        next_run_at, fixed_interval, max_runs = _resolve_agent_automation_schedule(
            request
        )
        try:
            automation = state.store_automation(
                title=request.title,
                flwr_aid=run.flwr_aid,
                agent_id=run.agent_id,
                start_run_request=StartRunRequest(user_prompt=prompt),
                next_run_at=next_run_at,
                fixed_interval=fixed_interval,
                max_runs=max_runs,
            )
        except ValueError as exc:
            raise FlowerError(
                ApiErrorCode.FAILED_TO_CREATE_RUN,
                f"Failed to create automation for agent_id={run.agent_id}.",
            ) from exc
        return StartAutomationResponse(
            automation_id=automation.automation_id,
            next_run_at=automation.next_run_at,
        )
    if not run.federation_id:
        raise FlowerError(
            ApiErrorCode.RUNTIME_AUTOMATION_CREATION_NOT_ALLOWED,
            "Space runs do not support federation automations.",
        )
    del request.start_run_request.connector_refs[:]
    del request.start_run_request.connector_ids[:]
    request.start_run_request.connector_ids.extend(
        state.get_run_connector_ids(run_id=run.run_id)
    )
    return start_control_automation(
        request,
        AuthenticatedUser(
            user_id=run.flwr_aid,
            handle=run.account_name,
        ),
        state,
    )


def push_object(
    request: PushObjectRequest,
    state: LinkState,
    task: Task,
) -> PushObjectResponse:
    """Push an object to the ObjectStore."""
    log(DEBUG, "Runtime.PushObject")
    run_id = task.run_id
    if request.node.node_id != SUPERLINK_NODE_ID:
        raise FlowerError(
            ApiErrorCode.RUNTIME_AUTHENTICATION_FAILED, "Unexpected node ID."
        )
    stored = state.store_object(
        run_id,
        request.session_id,
        request.object_id,
        request.object_content,
    )
    return PushObjectResponse(stored=stored)


def pull_object(
    request: PullObjectRequest,
    state: LinkState,
    task: Task,
) -> PullObjectResponse:
    """Pull an object from the ObjectStore."""
    log(DEBUG, "Runtime.PullObject")
    run_id = task.run_id
    if request.node.node_id != SUPERLINK_NODE_ID:
        raise FlowerError(
            ApiErrorCode.RUNTIME_AUTHENTICATION_FAILED, "Unexpected node ID."
        )

    content = state.get_object(run_id, request.object_id)
    if content is not None:
        return PullObjectResponse(
            object_found=True,
            object_available=content != b"",
            object_content=content,
        )
    return PullObjectResponse(object_found=False, object_available=False)


def confirm_message_received(
    request: ConfirmMessageReceivedRequest,
    state: LinkState,
    task: Task,
) -> ConfirmMessageReceivedResponse:
    """Confirm message received."""
    log(DEBUG, "Runtime.ConfirmMessageReceived")
    if request.run_id != task.run_id:
        raise FlowerError(
            ApiErrorCode.RUNTIME_AUTHENTICATION_FAILED,
            "ConfirmMessageReceived: Run ID does not match authenticated task's run ID",
        )
    state.acknowledge_messages([request.message_object_id])
    return ConfirmMessageReceivedResponse()
