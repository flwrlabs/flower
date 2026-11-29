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
"""Tests for the Flower CLI federation create command."""

from collections.abc import Iterator
from unittest.mock import Mock, patch

import pytest
from typer.testing import CliRunner

from flwr.cli.app import app
from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    CreateFederationRequest,
    CreateFederationResponse,
)
from flwr.proto.federation_pb2 import Federation  # pylint: disable=E0611
from flwr.supercore.control import ControlHttpClient

_CREATE_MODULE = "flwr.cli.federation.create"


@pytest.fixture(name="client")
def _client() -> Iterator[Mock]:
    """Use a mocked Control client from the CLI entry point."""
    control_client = Mock(spec=ControlHttpClient)
    with (
        patch(f"{_CREATE_MODULE}.migrate"),
        patch(f"{_CREATE_MODULE}.read_superlink_connection"),
        patch(
            f"{_CREATE_MODULE}.init_http_client_from_connection",
            return_value=control_client,
        ),
    ):
        yield control_client


@pytest.mark.parametrize(
    ("selector", "namespace", "short_name", "returned_id"),
    [
        ("demo", None, "demo", "@account/demo"),
        ("@team_dev/Cafe-2", "team_dev", "Cafe-2", "@team_dev/Cafe-2"),
        ("@team_dev/demo", "team_dev", "demo", "@account/demo"),
    ],
)
def test_create_federation_sends_selected_namespace(
    selector: str,
    namespace: str | None,
    short_name: str,
    returned_id: str,
    client: Mock,
) -> None:
    """Send the optional handle and print the ID returned by the server."""
    client.CreateFederation.return_value = CreateFederationResponse(
        federation=Federation(name=returned_id)
    )

    result = CliRunner().invoke(app, ["federation", "create", selector])

    assert result.exit_code == 0, result.output
    assert f"Federation '{returned_id}' created successfully." in result.output
    client.CreateFederation.assert_called_once_with(
        CreateFederationRequest(federation_name=short_name, handle=namespace)
    )


@pytest.mark.parametrize(
    "selector",
    [
        "@team",
        "team/demo",
        "@/demo",
        "@team/demo/name",
        "@team/2demo",
        "@team/demo_name",
        "@team /demo",
        "@téam/demo",
        "@team_dev/café",
    ],
)
def test_create_federation_rejects_invalid_selector(
    selector: str, client: Mock
) -> None:
    """Reject a malformed explicit selector before contacting the SuperLink."""
    result = CliRunner().invoke(app, ["federation", "create", selector])

    assert result.exit_code != 0
    assert "Invalid federation" in result.output
    client.CreateFederation.assert_not_called()
