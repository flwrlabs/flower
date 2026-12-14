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
"""SuperNode Runtime HTTP authentication integration tests."""

from pathlib import Path
from typing import cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from google.protobuf.message import Message
from httpx import Response

from flwr.common.constant import Status
from flwr.proto.message_pb2 import (  # pylint: disable=E0611
    PullObjectRequest,
    PullObjectResponse,
)
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    AcquireTaskRequest,
    AcquireTaskResponse,
    CreateTaskRequest,
    CreateTaskResponse,
    GetConnectorRequest,
    GetConnectorResponse,
    GetNodesRequest,
    GetRunSeriesEventsRequest,
    GetRunSeriesEventsResponse,
    GetSpaceEventsRequest,
    GetSpaceEventsResponse,
    PullTaskInputRequest,
    PullTaskInputResponse,
    PushTaskEventsRequest,
)
from flwr.proto.task_pb2 import TaskEvent  # pylint: disable=E0611
from flwr.supercore.auth import create_superexec_auth_metadata, derive_auth_secret
from flwr.supercore.constant import TASK_TOKEN_HEADER, TaskType
from flwr.supercore.dependencies.runtime import get_runtime_state
from flwr.supercore.error import ApiErrorCode, http_error_translator
from flwr.supercore.object_store import ObjectStoreFactory
from flwr.supercore.protobuf.constants import PROTOBUF_MEDIA_TYPE
from flwr.supercore.protobuf.translation import ProtobufTranslationMiddleware
from flwr.supercore.routers.runtime import router
from flwr.supercore.run import Run
from flwr.supernode.nodestate import NodeState, NodeStateFactory
from flwr.supernode.servicer.runtime import runtime_handlers
from flwr.supernode.servicer.runtime.datasets import bind_dataset_connector

_SUPEREXEC_SECRET = b"test-superexec-secret"
_ACQUIRE_TASK_METHOD = "/flwr.proto.Runtime/AcquireTask"


@pytest.fixture(name="state")
def fixture_state() -> NodeState:
    """Create an in-memory NodeState."""
    return NodeStateFactory(objectstore_factory=ObjectStoreFactory()).state()


def _create_app(state: NodeState, secret: bytes | None) -> FastAPI:
    """Create the Runtime HTTP application with real dependencies."""
    app = FastAPI()
    app.state.superexec_auth_secret = secret
    app.state.runtime_handlers = runtime_handlers
    app.include_router(router)
    app.add_middleware(ProtobufTranslationMiddleware)
    app.middleware("http")(http_error_translator)
    app.dependency_overrides[get_runtime_state] = lambda: state
    return app


@pytest.fixture(name="client")
def fixture_client(state: NodeState) -> TestClient:
    """Create a Runtime HTTP client with SuperExec auth enabled."""
    return TestClient(_create_app(state, _SUPEREXEC_SECRET))


@pytest.fixture(name="valid_token")
def fixture_valid_token(state: NodeState) -> str:
    """Claim the ClientApp task and return its token."""
    state.store_run(Run.create_empty(run_id=99))
    task_id = state.create_task(task_type=TaskType.CLIENT_APP, run_id=99, space_id=None)
    assert task_id is not None
    token = state.claim_task(task_id)
    assert token is not None
    return token


def _post(
    client: TestClient,
    path: str,
    proto_request: Message,
    *,
    token: str | None = None,
    auth_headers: dict[str, str] | None = None,
) -> Response:
    """Send a protobuf request with optional authentication headers."""
    headers = {"content-type": PROTOBUF_MEDIA_TYPE}
    if token is not None:
        headers[TASK_TOKEN_HEADER] = token
    if auth_headers is not None:
        headers.update(auth_headers)
    return cast(
        Response,
        client.post(
            f"/v1/runtime/{path}",
            content=proto_request.SerializeToString(),
            headers=headers,
        ),
    )


def test_runtime_flower_error_is_translated(
    client: TestClient, valid_token: str
) -> None:
    """Translate a handler FlowerError into its configured HTTP status."""
    response = _post(
        client, "create-task", CreateTaskRequest(type="unknown"), token=valid_token
    )

    assert response.status_code == 412
    assert response.json()["code"] == ApiErrorCode.RUNTIME_INVALID_TASK_CREATION_REQUEST


def test_create_task_uses_run_bound_connector(
    client: TestClient, state: NodeState, valid_token: str
) -> None:
    """Create a child task with the stored connector granted to its Run."""
    connector_id = state.create_connector("federation", "slack", "{}", "{}", "account")
    assert connector_id is not None
    assert state.bind_connectors_to_run(99, [connector_id])
    response = _post(
        client,
        "create-task",
        CreateTaskRequest(type=TaskType.CONNECTOR, connector_id=connector_id),
        token=valid_token,
    )
    assert response.status_code == 200
    task_id = CreateTaskResponse.FromString(response.content).task_id
    assert state.get_tasks(task_ids=[task_id])[0].connector_id == connector_id


def test_dataset_connector_task_tokens(
    client: TestClient, state: NodeState, tmp_path: Path
) -> None:
    """The same request succeeds only with the assigned connector's task token."""
    state.set_node_id(5)
    state.dataset_config = tmp_path / "policy.toml"
    state.dataset_config.write_text(
        '[dataset-mappings.alpha]\ntraining="approved"\n'
        '[datasets.approved]\nsource="/input"\n'
    )
    run = Run.create_empty(99)
    run.status.status = Status.RUNNING
    run.federation_id = "alpha"
    run.fab_hash = "bundle"
    state.store_run(run)
    state.fetch_live_run = lambda _: run
    bind_dataset_connector(state, run)
    app_id = state.create_task(TaskType.CLIENT_APP, 99, None, fab_hash=run.fab_hash)
    assert app_id is not None
    app_token = state.claim_task(app_id)
    assert app_token and state.activate_task(app_id)
    created = _post(
        client,
        "create-task",
        CreateTaskRequest(type=TaskType.CONNECTOR, connector_ref="dataset"),
        token=app_token,
    )
    assert created.status_code == 200
    child_id = CreateTaskResponse.FromString(created.content).task_id
    connector_token = state.claim_task(child_id)
    assert connector_token
    identity = _post(
        client, "pull-task-input", PullTaskInputRequest(), token=connector_token
    )
    assert identity.status_code == 200
    assert PullTaskInputResponse.FromString(identity.content).connector_ref == "dataset"

    request = GetConnectorRequest(dataset_input="training")
    assert _post(client, "get-connector", request).status_code == 401
    assert _post(client, "get-connector", request, token=app_token).status_code == 403
    allowed = _post(client, "get-connector", request, token=connector_token)
    assert allowed.status_code == 200
    assert GetConnectorResponse.FromString(allowed.content).connector_ref == "dataset"


def test_pull_object_denied_without_metadata_token(client: TestClient) -> None:
    """Protected routes should deny requests missing a task token."""
    response = _post(client, "pull-object", PullObjectRequest(object_id="obj-1"))

    assert response.status_code == 401
    assert response.json()["code"] == ApiErrorCode.RUNTIME_AUTHENTICATION_FAILED


def test_pull_object_denied_with_invalid_metadata_token(client: TestClient) -> None:
    """Protected routes should deny requests with an invalid task token."""
    response = _post(
        client,
        "pull-object",
        PullObjectRequest(object_id="obj-2"),
        token="invalid-token",
    )

    assert response.status_code == 401
    assert response.json()["code"] == ApiErrorCode.RUNTIME_AUTHENTICATION_FAILED


def test_pull_object_allows_with_valid_metadata_token(
    client: TestClient, valid_token: str
) -> None:
    """Protected routes should allow requests with a valid task token."""
    response = _post(
        client, "pull-object", PullObjectRequest(object_id="obj-3"), token=valid_token
    )

    assert response.status_code == 200
    assert isinstance(
        PullObjectResponse.FromString(response.content), PullObjectResponse
    )


def test_acquire_task_allows_with_superexec_metadata(
    client: TestClient, state: NodeState
) -> None:
    """Signed acquisition returns a task and its claim token."""
    task_id = state.create_task(task_type=TaskType.CLIENT_APP, run_id=99, space_id=None)
    assert task_id is not None
    proto_request = AcquireTaskRequest(supported_task_types=[TaskType.CLIENT_APP])
    headers = create_superexec_auth_metadata(
        auth_secret=derive_auth_secret(_SUPEREXEC_SECRET),
        method=_ACQUIRE_TASK_METHOD,
        request=proto_request,
    )

    response = _post(client, "acquire-task", proto_request, auth_headers=headers)

    assert response.status_code == 200
    claimed = AcquireTaskResponse.FromString(response.content)
    assert claimed.task.task_id == task_id
    assert claimed.token
    claimed_task = state.get_task_by_token(claimed.token)
    assert claimed_task is not None and claimed_task.task_id == task_id


def test_get_nodes_allows_auth_then_returns_permission_denied(
    client: TestClient, valid_token: str
) -> None:
    """GetNodes should authenticate, then reject ClientApp tasks."""
    response = _post(client, "get-nodes", GetNodesRequest(), token=valid_token)

    assert response.status_code == 403
    assert response.json()["code"] == ApiErrorCode.RUNTIME_ENDPOINT_UNAVAILABLE


def test_agent_events_round_trip(client: TestClient, state: NodeState) -> None:
    """AgentApp events should be readable through the SuperNode Runtime API."""
    run = Run.create_empty(run_id=99)
    run.series_id = 7
    state.store_run(run)
    task_id = state.create_task(
        task_type=TaskType.AGENT_APP, run_id=run.run_id, space_id=None
    )
    assert task_id is not None
    token = state.claim_task(task_id)
    assert token is not None
    task_event = TaskEvent(
        event="response.completed",
        data='{"type":"response.completed"}',
    )

    push_response = _post(
        client,
        "push-task-events",
        PushTaskEventsRequest(events=[task_event]),
        token=token,
    )
    get_response = _post(
        client,
        "get-run-series-events",
        GetRunSeriesEventsRequest(),
        token=token,
    )

    assert push_response.status_code == 200
    assert get_response.status_code == 200
    events = GetRunSeriesEventsResponse.FromString(get_response.content).events
    assert len(events) == 1
    assert events[0].run_id == run.run_id
    assert events[0].task_id == task_id
    assert events[0].event == task_event.event
    assert events[0].data == task_event.data


def test_space_events_return_only_local_events_in_authenticated_space(
    client: TestClient, state: NodeState
) -> None:
    """A task token reads local events only from its run's Space."""
    run = Run.create_empty(run_id=99)
    other_run = Run.create_empty(run_id=100)
    for current_run in (run, other_run):
        current_run.space_id = state.create_space(
            space_id=f"@alice/space-{current_run.run_id}", participants=[]
        ).id
        state.store_run(current_run)
        task_id = state.create_task(
            task_type=TaskType.AGENT_APP,
            run_id=current_run.run_id,
            space_id=current_run.space_id,
        )
        assert task_id is not None
        assert state.store_task_events(
            [
                TaskEvent(
                    run_id=current_run.run_id,
                    task_id=task_id,
                    event="message",
                    data="{}",
                )
            ]
        )

    token = state.claim_task(state.get_tasks(run_ids=[run.run_id])[0].task_id)
    assert token is not None
    response = _post(client, "get-space-events", GetSpaceEventsRequest(), token=token)

    assert response.status_code == 200
    events = GetSpaceEventsResponse.FromString(response.content).events
    assert [event.run_id for event in events] == [run.run_id]
