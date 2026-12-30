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
"""Tests for Context.dev web search."""

import traceback
from unittest.mock import Mock

import pytest
import requests

from ..definition import ConnectorExecutionContext
from . import CONNECTOR
from .context_dev import ContextWebSearchProvider

KEY = "synthetic-context-key"


def test_search_enables_highlights_and_records_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native execution maps Highlights and records the selected provider."""
    for env in (
        "FLWR_WEB_SEARCH_ENDPOINT",
        "BRAVE_API_KEY",
        "TAVILY_API_KEY",
        "EXA_API_KEY",
    ):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", KEY)
    response = Mock(status_code=200)
    response.json.return_value = {
        "results": [
            {
                "title": "Flower",
                "url": "https://flower.ai",
                "description": "Description",
                "highlights": {"code": "SUCCESS", "highlights": ["Relevant passage"]},
            }
        ]
    }
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    usage = Mock()
    result = CONNECTOR.executors["web_search"](
        {"query": " Flower "}, ConnectorExecutionContext({}, {}, usage)
    )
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
    assert post.call_args.kwargs["json"] == {
        "query": "Flower",
        "numResults": 10,
        "highlightsOptions": {"enabled": True},
    }
    assert post.call_args.kwargs["allow_redirects"] is False
    assert usage.record.call_args.args[0].provider == "context"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [],
        {},
        {"results": None},
        {"results": [], "partial": True},
        {"results": [None]},
        {"results": [{"title": "bad"}]},
    ],
)
def test_malformed_response_fails(
    monkeypatch: pytest.MonkeyPatch, payload: object
) -> None:
    """Malformed and partial replies are not successful empty searches."""
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", KEY)
    response = Mock(status_code=200)
    response.json.return_value = payload
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    with pytest.raises(RuntimeError, match="invalid|partial"):
        ContextWebSearchProvider().search("Flower")


@pytest.mark.parametrize("code", [301, 400, 401, 402, 403, 429, 500])
def test_provider_errors_are_safe(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    """HTTP error payloads and credentials stay out of exception traces."""
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", KEY)
    response = Mock(status_code=code, text=KEY)
    response.json.side_effect = ValueError(KEY)
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    with pytest.raises(RuntimeError) as caught:
        ContextWebSearchProvider().search("Flower")
    assert KEY not in "".join(traceback.format_exception(caught.value))


def test_transport_and_json_errors_are_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Suppressed transport/JSON tracebacks cannot reflect credential text."""
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", KEY)
    for error in (requests.RequestException(KEY), ValueError(KEY)):
        response = Mock(status_code=200)
        response.json.side_effect = error
        post = (
            Mock(side_effect=error)
            if isinstance(error, requests.RequestException)
            else Mock(return_value=response)
        )
        monkeypatch.setattr(requests, "post", post)
        with pytest.raises(RuntimeError) as caught:
            ContextWebSearchProvider().search("Flower")
        assert KEY not in "".join(traceback.format_exception(caught.value))


def test_empty_results_and_unavailable_highlights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty searches are valid and description snippets are explicitly labelled."""
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", KEY)
    response = Mock(status_code=200)
    monkeypatch.setattr(requests, "post", Mock(return_value=response))
    response.json.return_value = {"results": []}
    assert ContextWebSearchProvider().search("Flower") == {"results": []}
    response.json.return_value = {
        "results": [
            {
                "title": "Flower",
                "url": "https://flower.ai",
                "description": "Summary",
                "highlights": {"code": "TIMEOUT", "message": KEY, "highlights": None},
            }
        ]
    }
    assert ContextWebSearchProvider().search("Flower") == {
        "results": [
            {
                "title": "Flower",
                "url": "https://flower.ai",
                "snippet": "Search description: Summary",
                "published_at": None,
            }
        ]
    }


def test_missing_key_and_empty_query_do_not_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject incomplete configuration and blank queries before networking."""
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.delenv("CONTEXT_DEV_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="CONTEXT_DEV_API_KEY"):
        ContextWebSearchProvider()
    monkeypatch.setenv("CONTEXT_DEV_API_KEY", KEY)
    with pytest.raises(ValueError):
        ContextWebSearchProvider().search(" ")
    post.assert_not_called()
