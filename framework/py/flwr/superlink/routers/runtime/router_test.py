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
"""Tests for the Runtime API router."""

import inspect
from typing import cast
from unittest.mock import Mock

from fastapi import Depends, FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from google.protobuf.message import Message
from httpx import Response
from pytest import MonkeyPatch

from flwr.proto.runseries_pb2 import CompactedContext  # pylint: disable=E0611
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    AcquireTaskRequest,
    GetCompactedContextsRequest,
    GetCompactedContextsResponse,
    GetConnectorToolPermissionsRequest,
    GetNodesRequest,
    GetNodesResponse,
    GetRunSeriesEventsRequest,
    GetRunSeriesEventsResponse,
    GetSpaceEventsRequest,
    GetSpaceEventsResponse,
    PutCompactedContextRequest,
    PutCompactedContextResponse,
)
from flwr.proto.task_pb2 import Task  # pylint: disable=E0611
from flwr.server.superlink.linkstate import LinkState
from flwr.supercore.constant import (
    FLWR_COMPONENT_NAME_METADATA_KEY,
    FLWR_PACKAGE_NAME_METADATA_KEY,
    FLWR_PACKAGE_VERSION_METADATA_KEY,
)
from flwr.supercore.dependencies.runtime import get_runtime_state, get_task
from flwr.supercore.dependencies.version import VersionDependency
from flwr.supercore.error import ApiErrorCode, http_error_translator
from flwr.supercore.protobuf.constants import PROTOBUF_MEDIA_TYPE
from flwr.supercore.protobuf.translation import (
    PROTOBUF_REQUEST_TYPES,
    ProtobufTranslationMiddleware,
)
from flwr.supercore.routers.runtime import router
from flwr.supercore.servicer.runtime import runtime_handlers as core_runtime_handlers
from flwr.superlink.servicer.runtime import runtime_handlers

_SUPEREXEC_PATHS = {
    "/v1/runtime/acquire-task",
}


def _create_app(
    state: LinkState,
    *,
    task: Task | None = None,
    superexec_auth_secret: bytes | None = None,
) -> FastAPI:
    """Create a minimal app containing the Runtime API stack."""
    app = FastAPI()
    app.state.superexec_auth_secret = superexec_auth_secret
    app.state.runtime_handlers = runtime_handlers
    app.include_router(
        router,
        dependencies=[
            Depends(
                VersionDependency(
                    component_name="SuperLink",
                    connection_name="Caller <-> SuperLink Runtime API",
                )
            )
        ],
    )
    app.add_middleware(ProtobufTranslationMiddleware)
    app.middleware("http")(http_error_translator)
    app.dependency_overrides[get_runtime_state] = lambda: state
    if task is not None:
        app.dependency_overrides[get_task] = lambda: task
    return app


def _post(client: TestClient, path: str, request: Message) -> Response:
    """Post a protobuf request to a Runtime route."""
    return cast(
        Response,
        client.post(
            path,
            content=request.SerializeToString(),
            headers={"content-type": PROTOBUF_MEDIA_TYPE},
        ),
    )


def test_runtime_route_rejects_incompatible_version() -> None:
    """Runtime routes should reject peers from a different Flower release."""
    client = TestClient(_create_app(Mock(spec=LinkState)))

    response = client.post(
        "/v1/runtime/acquire-task",
        content=AcquireTaskRequest().SerializeToString(),
        headers={
            "content-type": PROTOBUF_MEDIA_TYPE,
            FLWR_PACKAGE_NAME_METADATA_KEY: "flwr",
            FLWR_PACKAGE_VERSION_METADATA_KEY: "0.0.1",
            FLWR_COMPONENT_NAME_METADATA_KEY: "SuperExec",
        },
    )

    assert response.status_code == 412
    assert response.json()["code"] == ApiErrorCode.RUNTIME_VERSION_INCOMPATIBLE


def test_all_runtime_routes_have_protobuf_request_types() -> None:
    """Every Runtime route has exactly one protobuf request type mapping."""
    route_keys = {
        (method, route.path)
        for route in router.routes
        if isinstance(route, APIRoute)
        for method in (route.methods or set())
    }
    runtime_request_types = {
        route_key
        for route_key in PROTOBUF_REQUEST_TYPES
        if route_key[1].startswith("/v1/runtime/")
    }

    assert route_keys == runtime_request_types


def test_all_runtime_routes_declare_protobuf_openapi_contracts() -> None:
    """Document every Runtime route as protobuf-over-HTTP."""
    schema = _create_app(Mock(spec=LinkState)).openapi()
    runtime_routes = [route for route in router.routes if isinstance(route, APIRoute)]

    assert runtime_routes
    for route in runtime_routes:
        operation = schema["paths"][route.path]["post"]
        request_body = operation["requestBody"]
        success_content = operation["responses"]["200"]["content"]

        assert operation["description"] == inspect.getdoc(
            inspect.unwrap(route.endpoint)
        )
        assert request_body["required"] is True
        assert request_body["content"] == {
            PROTOBUF_MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}}
        }
        assert success_content == {
            PROTOBUF_MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}}
        }


def test_runtime_routes_declare_expected_security() -> None:
    """Only task-authenticated routes declare the task-token security scheme."""
    schema = _create_app(Mock(spec=LinkState)).openapi()

    for path, path_item in schema["paths"].items():
        security = path_item["post"].get("security", [])
        if path in _SUPEREXEC_PATHS:
            assert security == []
        else:
            assert security == [{"RuntimeTaskToken": []}]


def test_get_connector_tool_permissions_returns_server_error() -> None:
    """The placeholder raises a standard error until grant lookup is wired."""
    client = TestClient(_create_app(Mock(spec=LinkState), task=Task(task_id=123)))

    response = _post(
        client,
        "/v1/runtime/get-connector-tool-permissions",
        GetConnectorToolPermissionsRequest(connector_ids=[42, 73]),
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}


def test_get_nodes_delegates_with_authenticated_task(
    monkeypatch: MonkeyPatch,
) -> None:
    """Task-authenticated routes pass the resolved task to their handler."""
    state = Mock(spec=LinkState)
    task = Task(task_id=123)
    expected = GetNodesResponse()
    handler = Mock(return_value=expected)
    monkeypatch.setattr(runtime_handlers, "get_nodes", handler)
    client = TestClient(_create_app(state, task=task))
    request = GetNodesRequest()

    response = _post(client, "/v1/runtime/get-nodes", request)

    assert response.status_code == 200
    assert GetNodesResponse.FromString(response.content) == expected
    handler.assert_called_once_with(request, state, task)


def test_get_run_series_events_delegates_with_authenticated_task(
    monkeypatch: MonkeyPatch,
) -> None:
    """Run-series event requests should pass the authenticated task."""
    state = Mock(spec=LinkState)
    task = Task(task_id=123)
    expected = GetRunSeriesEventsResponse()
    handler = Mock(return_value=expected)
    monkeypatch.setattr(runtime_handlers, "get_run_series_events", handler)
    client = TestClient(_create_app(state, task=task))
    request = GetRunSeriesEventsRequest()

    response = _post(client, "/v1/runtime/get-run-series-events", request)

    assert response.status_code == 200
    assert GetRunSeriesEventsResponse.FromString(response.content) == expected
    handler.assert_called_once_with(request, state, task)


def test_get_space_events_delegates_with_authenticated_task(
    monkeypatch: MonkeyPatch,
) -> None:
    """Space event requests pass the authenticated task to the handler."""
    state = Mock(spec=LinkState)
    task = Task(task_id=123)
    expected = GetSpaceEventsResponse()
    handler = Mock(return_value=expected)
    monkeypatch.setattr(core_runtime_handlers, "get_space_events", handler)
    client = TestClient(_create_app(state, task=task))
    request = GetSpaceEventsRequest()

    response = _post(client, "/v1/runtime/get-space-events", request)

    assert response.status_code == 200
    assert GetSpaceEventsResponse.FromString(response.content) == expected
    handler.assert_called_once_with(request, state, task)


def test_get_compacted_contexts_delegates_with_authenticated_task(
    monkeypatch: MonkeyPatch,
) -> None:
    """The summary route passes the authenticated task to its handler."""
    state = Mock(spec=LinkState)
    task = Task(task_id=123)
    client = TestClient(_create_app(state, task=task))
    request = GetCompactedContextsRequest()
    expected = GetCompactedContextsResponse()
    handler = Mock(return_value=expected)
    monkeypatch.setattr(core_runtime_handlers, "get_compacted_contexts", handler)

    response = _post(client, "/v1/runtime/get-compacted-contexts", request)

    assert response.status_code == 200
    assert GetCompactedContextsResponse.FromString(response.content) == expected
    handler.assert_called_once_with(request, state, task)


def test_put_compacted_context_delegates_with_authenticated_task(
    monkeypatch: MonkeyPatch,
) -> None:
    """The summary write route passes the authenticated task to its handler."""
    state = Mock(spec=LinkState)
    task = Task(task_id=123)
    client = TestClient(_create_app(state, task=task))
    request = PutCompactedContextRequest(
        context=CompactedContext(through_event_id=9, text="Summary")
    )
    handler = Mock(return_value=PutCompactedContextResponse())
    monkeypatch.setattr(core_runtime_handlers, "put_compacted_context", handler)

    response = _post(client, "/v1/runtime/put-compacted-context", request)

    assert response.status_code == 200
    assert (
        PutCompactedContextResponse.FromString(response.content) == handler.return_value
    )
    handler.assert_called_once_with(request, state, task)


def test_superexec_route_rejects_unsigned_request_when_auth_is_enabled() -> None:
    """SuperExec-authenticated routes reject missing signature headers."""
    state = Mock(spec=LinkState)
    client = TestClient(_create_app(state, superexec_auth_secret=b"superexec-secret"))

    response = _post(client, "/v1/runtime/acquire-task", AcquireTaskRequest())

    assert response.status_code == 401
    assert response.json() == {
        "detail": "Authentication failed.",
        "code": ApiErrorCode.RUNTIME_AUTHENTICATION_FAILED.value,
    }
