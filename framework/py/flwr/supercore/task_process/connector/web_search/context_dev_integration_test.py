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
"""Context connector integration through real HTTP and serialized usage recording."""

import json
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from flwr.proto.runtime_pb2 import RecordTaskUsageRequest  # pylint: disable=E0611
from flwr.supercore.task_process.usage import TaskUsageRecorder

from ..registry import invoke_connector
from . import context_dev

KEY = "synthetic-context-quote'\\key"


@pytest.fixture(name="context_http")
def context_http_fixture() -> Iterator[tuple[str, list[str]]]:
    """Serve a bounded local API without replacing requests or its transport."""
    queries: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        """Receive strict fixture requests over the real loopback socket."""

        def do_POST(self) -> None:  # pylint: disable=invalid-name
            """Serve a controlled API response after checking the native request."""
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            query = payload.get("query", "")
            queries.append(query)
            status = 200
            if self.path != "/v1/web/search":
                status = 404
            elif self.headers.get("Authorization") != f"Bearer {KEY}":
                status = 401
            elif payload != {
                "query": query,
                "numResults": 10,
                "highlightsOptions": {"enabled": True},
            }:
                status = 400
            elif query == "denied":
                status = 401
            if query == "slow":
                time.sleep(0.5)
            body = (
                {
                    "results": [
                        {
                            "title": "Flower",
                            "url": "https://flower.ai",
                            "highlights": {
                                "code": "SUCCESS",
                                "highlights": ["Relevant passage"],
                            },
                        }
                    ]
                }
                if status == 200
                else {"error": KEY}
            )
            encoded = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(encoded)

        def log_message(
            self, format: str, *args: object  # pylint: disable=redefined-builtin
        ) -> None:
            """Silence the standard handler API without logging fixture traffic."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = False
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", queries
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


class UsageSink:
    """Capture protobuf messages, without claiming authenticated persistence."""

    def __init__(self) -> None:
        self.events: list[RecordTaskUsageRequest] = []

    def RecordTaskUsage(  # pylint: disable=invalid-name
        self, request: RecordTaskUsageRequest
    ) -> None:
        """Record a protobuf copy as the receiving Runtime API would parse it."""
        self.events.append(
            RecordTaskUsageRequest.FromString(request.SerializeToString())
        )


def test_context_connector_http_contract(
    context_http: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise registry requests, real deadlines and successful usage recording."""
    for env in (
        "FLWR_WEB_SEARCH_ENDPOINT",
        "BRAVE_API_KEY",
        "TAVILY_API_KEY",
        "EXA_API_KEY",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", KEY)
    assert context_dev.CONTEXT_SEARCH_URL == "https://api.context.dev/v1/web/search"
    assert context_dev.REQUEST_TIMEOUT == 60.0
    endpoint, queries = context_http
    monkeypatch.setattr(context_dev, "CONTEXT_SEARCH_URL", f"{endpoint}/v1/web/search")
    sink = UsageSink()
    recorder = TaskUsageRecorder(sink)
    result = invoke_connector("web_search", {"query": " Flower "}, recorder)
    assert result == {
        "results": [
            {
                "title": "Flower",
                "url": "https://flower.ai",
                "snippet": "Relevant passage",
                "published_at": None,
            }
        ]
    }
    assert len(sink.events) == 1
    assert sink.events[0].task_usage.provider == "context"
    assert sink.events[0].task_usage.usage_type == "web_search"
    for query, message in (("denied", "HTTP 401"), ("slow", "request failed\\.")):
        if query == "slow":
            monkeypatch.setattr(context_dev, "REQUEST_TIMEOUT", 0.1)
        with pytest.raises(RuntimeError, match=message) as caught:
            invoke_connector("web_search", {"query": query}, recorder)
        trace = "".join(traceback.format_exception(caught.value))
        assert KEY not in trace and repr(KEY)[1:-1] not in trace
        assert len(sink.events) == 1
    assert queries == ["Flower", "denied", "slow"]
