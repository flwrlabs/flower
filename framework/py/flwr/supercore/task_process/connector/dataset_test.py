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
"""Tests for the connector's authenticated site-service contract."""

import time
from contextlib import nullcontext
from unittest.mock import Mock, patch

import httpx
import pytest

from flwr.supercore.typing import JSONObject

from .registry import credential_request, invoke_connector


def test_dataset_selector() -> None:
    """Extra arguments cannot influence the binding lookup."""
    request = credential_request("dataset_open", {"name": "training"})
    assert request is not None and request.dataset_input == "training"
    invalid = credential_request(
        "dataset_open", {"name": "training", "source": "/other"}
    )
    assert invalid is not None and invalid.HasField("dataset_input")
    assert invalid.dataset_input == ""


def _invoke(manifest: JSONObject) -> JSONObject:
    response = httpx.Response(
        200, request=httpx.Request("POST", "https://site/open"), json=manifest
    )
    with (
        patch("httpx.stream", return_value=nullcontext(response)) as send,
        patch(
            "flwr.supercore.task_process.connector.dataset.TaskIdentity", task_id=123
        ),
    ):
        result = invoke_connector(
            tool_name="dataset_open",
            arguments={"name": "training"},
            credentials={"token": "site-token"},
            config={
                "dataset": "local-id",
                "service": "https://site/open",
                "download-host": "storage.test",
            },
            usage_recorder=Mock(),
        )
    assert send.call_args.kwargs["headers"]["Authorization"] == "Bearer site-token"
    assert send.call_args.kwargs["headers"]["X-Request-ID"] == "123"
    assert send.call_args.kwargs["json"] == {
        "dataset_id": "local-id",
        "expires_in": 300,
    }
    assert send.call_args.kwargs["follow_redirects"] is False
    assert isinstance(result, dict)
    return result


def test_service_response() -> None:
    """Expose the file grant only, dropping unrelated service metadata."""
    expiry = int(time.time()) + 60
    files: JSONObject = {"file.bin": "https://storage.test/file.bin?signature"}
    assert _invoke({"expires_at": expiry, "files": files, "token": "secret"}) == {
        "expires_at": expiry,
        "files": files,
        "request_id": "123",
    }


@pytest.mark.parametrize(
    ("url", "duration"),
    [
        ("https://other.test/file", 60),
        ("http://storage.test/file", 60),
        ("https://storage.test/file", -1),
        ("https://storage.test/file", 3600),
    ],
)
def test_invalid_service_grant(url: str, duration: int) -> None:
    """Reject unapproved origins and invalid or excessive lifetimes."""
    with pytest.raises(ValueError):
        _invoke({"expires_at": int(time.time()) + duration, "files": {"file": url}})
