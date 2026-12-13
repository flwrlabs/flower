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
"""Tests for the public ClientApp dataset reader."""

from http.client import HTTPException
from pathlib import Path
from time import time
from unittest.mock import MagicMock, Mock, patch

import pytest

from flwr.app import Context, RecordDict
from flwr.clientapp import open_dataset
from flwr.clientapp.dataset import dataset_session
from flwr.supercore.runtime.connector_client import ConnectorClient


def _context() -> Context:
    return Context(1, 2, {"dataset-federation": "forged"}, RecordDict(), {})


def test_mount_requires_current_context(tmp_path: Path) -> None:
    """Only the current task can use the session. No App identity is forwarded."""
    context = _context()
    with (
        dataset_session(context, Mock()),
        patch.object(
            ConnectorClient, "call_connector", return_value={"directory": str(tmp_path)}
        ) as call,
    ):
        with pytest.raises(RuntimeError, match="active ClientApp"):
            with open_dataset("training", context=_context(), reader=Path):
                pytest.fail()
        with open_dataset("training", context=context, reader=Path) as directory:
            assert directory == tmp_path
        assert call.call_count == 1
        assert call.call_args.kwargs["arguments"] == {"name": "training"}
    with pytest.raises(RuntimeError, match="active ClientApp"):
        with open_dataset("training", context=context, reader=Path):
            pytest.fail()


@pytest.mark.parametrize("failure", [None, "reader", "network"])
def test_staged_lifetime(failure: str | None) -> None:
    """Clean up multi-file inputs on completion, reader error and partial transfer."""
    context = _context()
    destinations = []

    def download(url: str, path: Path) -> None:
        destinations.append(path)
        if failure == "network" and len(destinations) == 2:
            raise HTTPException(url)
        path.write_bytes(b"data")

    grant = {
        "expires_at": int(time()) + 60,
        "files": {"a": "https://site/a", "parts/b": "https://site/b?secret"},
    }
    with (
        dataset_session(context, Mock()),
        patch.object(ConnectorClient, "call_connector", return_value=grant),
        patch("flwr.clientapp.dataset._download", side_effect=download),
    ):
        try:
            with open_dataset("training", context=context, reader=Path) as directory:
                assert failure != "network"
                assert (directory / "parts/b").read_bytes() == b"data"
                if failure == "reader":
                    raise RuntimeError("Reader failed.")
        except RuntimeError as exc:
            assert failure is not None
            assert str(exc) == (
                "Reader failed." if failure == "reader" else "Dataset download failed."
            )
    assert len(destinations) == 2
    assert not destinations[0].parent.exists()


@pytest.mark.parametrize(
    "member", ["../x", "/etc/input", "C:/input", "a//b", "a\\b", "a/./b", ""]
)
def test_reject_unsafe_paths(member: str) -> None:
    """Reject unsafe manifest paths before any transfer."""
    context = _context()
    grant = {"expires_at": int(time()) + 60, "files": {member: "https://site/url"}}
    with (
        dataset_session(context, Mock()),
        patch.object(ConnectorClient, "call_connector", return_value=grant),
        patch("flwr.clientapp.dataset._download") as download,
    ):
        with pytest.raises(RuntimeError, match="Invalid dataset member"):
            with open_dataset("training", context=context, reader=Path):
                pytest.fail()
        download.assert_not_called()


@pytest.mark.parametrize(("status", "remaining"), [(302, 0), (200, 12)])
def test_incomplete_or_redirected_response(status: int, remaining: int) -> None:
    """Do not pass partial downloads to readers or follow a redirect."""
    grant = {
        "expires_at": int(time()) + 60,
        "files": {"item": "https://site/item?secret"},
    }
    context = _context()
    response = MagicMock(status=status, length=remaining)
    response.read.side_effect = [b"short", b""]
    reader = Mock()
    with (
        dataset_session(context, Mock()),
        patch.object(ConnectorClient, "call_connector", return_value=grant),
        patch("flwr.clientapp.dataset.HTTPSConnection") as connection,
    ):
        connection.return_value.getresponse.return_value.__enter__.return_value = (
            response
        )
        with pytest.raises(RuntimeError, match="Dataset download failed"):
            with open_dataset("training", context=context, reader=reader):
                pytest.fail()
        reader.assert_not_called()
        connection.return_value.request.assert_called_once_with("GET", "/item?secret")
        connection.return_value.close.assert_called_once()
