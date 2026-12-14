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
"""Exchange a site-issued binding for a directory or short-lived download URLs."""

from __future__ import annotations

import ssl
import time
from urllib.parse import urlsplit

import httpx

from flwr.proto.runtime_pb2 import GetConnectorRequest  # pylint: disable=E0611
from flwr.supercore.task_identity import TaskIdentity
from flwr.supercore.typing import JSONObject
from flwr.supercore.utils import strict_json_loads_object

from .definition import ConnectorDefinition, ConnectorExecutionContext

_LIFETIME = 300
_MAX_MANIFEST_BYTES = 1024 * 1024


def _credential_request(arguments: JSONObject) -> GetConnectorRequest:
    """Send only a logical name. Invalid selectors receive an audited denial."""
    name = arguments.get("name")
    if len(arguments) != 1 or not isinstance(name, str):
        name = ""
    return GetConnectorRequest(dataset_input=name)


def _open_dataset(
    _arguments: JSONObject, context: ConnectorExecutionContext
) -> JSONObject:
    """Only use the binding supplied by SuperNode, never an App-supplied endpoint."""
    config = context.config
    if "directory" in config:
        return {"directory": config["directory"]}

    # Keep the service token on the control path. Never follow redirects or
    # forward it to the download host. Limit the size of the returned manifest.
    service = config["service"]
    host = config["download-host"]
    if not isinstance(service, str) or not isinstance(host, str):
        raise ValueError("Invalid dataset service configuration.")
    endpoint = httpx.URL(service)
    if endpoint.scheme != "https" or not endpoint.host or endpoint.userinfo:
        raise ValueError("Invalid dataset service endpoint.")
    with httpx.stream(
        "POST",
        endpoint,
        headers={
            "Authorization": f"Bearer {context.credentials['token']}",
            # Let the site correlate issuance with the SuperNode decision.
            "X-Request-ID": str(TaskIdentity.task_id),
            "Accept-Encoding": "identity",
        },
        json={"dataset_id": config["dataset"], "expires_in": _LIFETIME},
        timeout=15,
        follow_redirects=False,
        trust_env=False,
        verify=ssl.create_default_context(),
    ) as response:
        response.raise_for_status()
        if response.headers.get("Content-Encoding", "identity") != "identity":
            raise ValueError("Expected an uncompressed dataset manifest.")
        body = bytearray()
        for chunk in response.iter_bytes():
            body.extend(chunk)
            if len(body) > _MAX_MANIFEST_BYTES:
                raise ValueError("Dataset manifest too large.")
    manifest = strict_json_loads_object(body)

    # Only return scoped URLs. Drop provider-specific fields and error bodies.
    expires = manifest.get("expires_at")
    files = manifest.get("files")
    if (
        not isinstance(expires, int)
        or not time.time() < expires <= time.time() + _LIFETIME
    ):
        raise ValueError("Invalid dataset expiration.")
    if not isinstance(files, dict) or not files:
        raise ValueError("Invalid dataset file list.")
    for url in files.values():
        if not isinstance(url, str):
            raise ValueError("Invalid dataset URL.")
        target = urlsplit(url)
        if (
            target.scheme != "https"
            or target.netloc != host
            or target.username is not None
        ):
            raise ValueError("Unexpected dataset download origin.")
    return {
        "files": files,
        "expires_at": expires,
        "request_id": str(TaskIdentity.task_id),
    }


# The operation is private to the Runtime and absent from model-facing tools.
CONNECTOR = ConnectorDefinition(
    ref="dataset",
    tools=(),
    executors={"dataset_open": _open_dataset},
    credential_request=_credential_request,
)
