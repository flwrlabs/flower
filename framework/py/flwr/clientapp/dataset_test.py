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
from unittest.mock import ANY, MagicMock, Mock, patch

import pytest

from flwr.clientapp import open_dataset
from flwr.clientapp.dataset import dataset_session
from flwr.supercore.task_process import call_connector as connector_module


def test_mount_requires_active_session(tmp_path: Path) -> None:
    """Only the current task can use the session. No App identity is forwarded."""
    client = Mock()
    with (
        dataset_session(client),
        patch.object(
            connector_module,
            "call_connector",
            return_value={"directory": str(tmp_path)},
        ) as call,
    ):
        with open_dataset("training") as directory:
            assert directory == tmp_path
        call.assert_called_once_with(
            client,
            connector_ref="dataset",
            name="dataset_open",
            call_id=ANY,
            arguments={"name": "training"},
        )
    with pytest.raises(RuntimeError, match="active ClientApp"):
        with open_dataset("training"):
            pytest.fail()


@pytest.mark.parametrize("failure", [None, "reader", "network"])
def test_staged_lifetime(failure: str | None) -> None:
    """Clean up multi-file inputs on completion, reader error and partial transfer."""
    destinations = []

    def download(url: str, path: Path, request_id: str) -> None:
        assert request_id == "123"
        destinations.append(path)
        if failure == "network" and len(destinations) == 2:
            raise HTTPException(url)
        path.write_bytes(b"data")

    grant = {
        "request_id": "123",
        "expires_at": int(time()) + 60,
        "files": {"a": "https://site/a", "parts/b": "https://site/b?secret"},
    }
    with (
        dataset_session(Mock()),
        patch.object(connector_module, "call_connector", return_value=grant),
        patch("flwr.clientapp.dataset._download", side_effect=download),
    ):
        try:
            with open_dataset("training") as directory:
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
    grant = {
        "request_id": "123",
        "expires_at": int(time()) + 60,
        "files": {member: "https://site/url"},
    }
    with (
        dataset_session(Mock()),
        patch.object(connector_module, "call_connector", return_value=grant),
        patch("flwr.clientapp.dataset._download") as download,
    ):
        with pytest.raises(RuntimeError, match="Invalid dataset member"):
            with open_dataset("training"):
                pytest.fail()
        download.assert_not_called()


@pytest.mark.parametrize(("status", "remaining"), [(302, 0), (200, 12)])
def test_incomplete_or_redirected_response(status: int, remaining: int) -> None:
    """Do not pass partial downloads to readers or follow a redirect."""
    grant = {
        "request_id": "123",
        "expires_at": int(time()) + 60,
        "files": {"item": "https://site/item?secret"},
    }
    response = MagicMock(status=status, length=remaining)
    response.read.side_effect = [b"short", b""]
    with (
        dataset_session(Mock()),
        patch.object(connector_module, "call_connector", return_value=grant),
        patch("flwr.clientapp.dataset.HTTPSConnection") as connection,
    ):
        connection.return_value.getresponse.return_value.__enter__.return_value = (
            response
        )
        with pytest.raises(RuntimeError, match="Dataset download failed"):
            with open_dataset("training"):
                pytest.fail()
        connection.return_value.request.assert_called_once_with(
            "GET", "/item?secret", headers={"User-Agent": "flwr-dataset/123"}
        )
        connection.return_value.close.assert_called_once()
