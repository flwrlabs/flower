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
"""Read a site-approved dataset within a ClientApp task."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import urlsplit
from uuid import uuid4

from flwr.app import Context

if TYPE_CHECKING:
    from flwr.supercore.runtime import RuntimeHttpClient

_Loader = TypeVar("_Loader")
_active_task: ContextVar[tuple[Context, RuntimeHttpClient] | None] = ContextVar(
    "flwr_clientapp_dataset_task", default=None
)


@contextmanager
def dataset_session(context: Context, client: RuntimeHttpClient) -> Iterator[None]:
    """Keep the authenticated client out of serializable App state."""
    token = _active_task.set((context, client))
    try:
        yield
    finally:
        _active_task.reset(token)


def _download(url: str, path: Path) -> None:
    """Stream one HTTPS response to disk without logging or redirecting signed URLs."""
    target = urlsplit(url)
    if target.scheme != "https" or not target.hostname or target.username is not None:
        raise ValueError("Invalid dataset URL.")
    connection = HTTPSConnection(target.netloc, timeout=30)
    try:
        resource = target.path or "/"
        if target.query:
            resource += "?" + target.query
        connection.request("GET", resource)
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError("Unexpected download status.")
            with path.open("xb") as output:
                copyfileobj(response, output)
            if response.length:
                raise ValueError("Incomplete download.")
    finally:
        connection.close()


@contextmanager
def open_dataset(
    name: str,
    *,
    context: Context,
    reader: Callable[[Path], _Loader],
) -> Iterator[_Loader]:
    """Open a dataset authorized by the local SuperNode.

    Parameters
    ----------
    name : str
        Logical input name configured for this federation.
    context : Context
        Context of the active ClientApp invocation.
    reader : Callable[[Path], _Loader]
        Function accepting a directory and returning an application-specific reader.

    Yields
    ------
    _Loader
        The reader's result. Consume lazy readers inside the block so staged
        files remain available.
    """
    # Import the task transport only in ClientApps that actually request data.
    # pylint: disable-next=import-outside-toplevel
    from flwr.supercore.runtime.connector_client import ConnectorClient

    active = _active_task.get()
    if active is None or active[0] is not context:
        raise RuntimeError("Dataset access requires the active ClientApp context.")
    grant = ConnectorClient(active[1]).call_connector(
        connector_ref="dataset",
        name="dataset_open",
        call_id=uuid4().hex,
        arguments={"name": name},
    )
    if not isinstance(grant, dict):
        raise RuntimeError("Invalid dataset response.")

    # Operator-provided read-only mounts can be consumed in place.
    directory = grant.get("directory")
    if isinstance(directory, str):
        path = Path(directory)
        if not path.is_absolute() or not path.is_dir():
            raise NotADirectoryError("Dataset mount unavailable.")
        yield reader(path)
        return

    # Offer the same directory contract for multi-file remote datasets. The
    # temporary tree is private and is removed even when a later transfer fails.
    files = grant.get("files")
    expires = grant.get("expires_at")
    if not isinstance(files, dict) or not files or not isinstance(expires, int):
        raise RuntimeError("Invalid dataset response.")
    with TemporaryDirectory(prefix="flwr-dataset-") as temp:
        for member, url in files.items():
            if (
                not isinstance(url, str)
                or ":" in member
                or "\\" in member
                or "\0" in member
                or any(part in {"", ".", ".."} for part in member.split("/"))
            ):
                raise RuntimeError("Invalid dataset member.")
            if expires <= time.time():
                raise RuntimeError("Dataset access expired.")
            destination = Path(temp) / member
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                _download(url, destination)
            except (OSError, ValueError, HTTPException):
                raise RuntimeError("Dataset download failed.") from None
        yield reader(Path(temp))
