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
"""Context.dev-backed web search adapter."""

import os
from collections.abc import Sequence
from typing import cast

import requests

from flwr.supercore.typing import JSONObject, JSONValue

CONTEXT_SEARCH_URL = "https://api.context.dev/v1/web/search"
REQUEST_TIMEOUT = 60.0


class ContextWebSearchProvider:
    """Context.dev Search API adapter with query-relevant Highlights."""

    name = "context"
    env = "CONTEXT_DEV_API_KEY"

    def __init__(self) -> None:
        self._api_key = os.getenv(self.env, "").strip()
        if not self._api_key:
            raise RuntimeError(f"Environment variable {self.env} is required.")

    def search(self, query: str) -> JSONObject:
        """Execute one Context.dev search request."""
        if not query.strip():
            raise ValueError("web search requires a non-empty query.")

        # Keep credentials on the API origin and request excerpts, not full pages.
        try:
            response = requests.post(
                CONTEXT_SEARCH_URL,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "query": query.strip(),
                    "numResults": 10,
                    "highlightsOptions": {"enabled": True},
                },
                timeout=REQUEST_TIMEOUT,
                allow_redirects=False,
            )
        except requests.RequestException:
            raise RuntimeError("context web search request failed.") from None
        # Provider diagnostics may contain credentials; report only the status.
        if response.status_code != 200:
            raise RuntimeError(
                f"context web search request failed: HTTP {response.status_code}."
            )
        try:
            payload = response.json()
        except ValueError:
            raise RuntimeError("context web search returned invalid JSON.") from None
        if not isinstance(payload, dict):
            raise RuntimeError("context web search returned invalid JSON.")
        if payload.get("partial", False) is not False:
            raise RuntimeError("context web search returned partial results.")
        return {
            "results": cast(
                Sequence[JSONValue], _parse_results(cast(JSONObject, payload))
            )
        }


def _parse_results(payload: JSONObject) -> list[JSONObject]:
    """Validate up to ten results; reject malformed entries to avoid partial success."""
    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise RuntimeError("context web search returned invalid results.")
    results: list[JSONObject] = []
    for item in raw_results[:10]:
        if not isinstance(item, dict):
            raise RuntimeError("context web search returned invalid results.")
        title, url = item.get("title"), item.get("url")
        if (
            not isinstance(title, str)
            or not title.strip()
            or not isinstance(url, str)
            or not url.strip()
        ):
            raise RuntimeError("context web search returned invalid results.")
        # Only SUCCESS passages are excerpts; label search descriptions separately.
        highlights = item.get("highlights")
        snippet = None
        if isinstance(highlights, dict) and highlights.get("code") == "SUCCESS":
            passages = highlights.get("highlights")
            if not isinstance(passages, list) or not all(
                isinstance(p, str) for p in passages
            ):
                raise RuntimeError("context web search returned invalid Highlights.")
            snippet = "\n".join(p.strip() for p in passages if p.strip()) or None
        if snippet is None:
            description = item.get("description")
            if isinstance(description, str) and description.strip():
                snippet = f"Search description: {description.strip()}"
        results.append(
            {
                "title": title.strip(),
                "url": url.strip(),
                "snippet": snippet,
                "published_at": None,
            }
        )
    return results
