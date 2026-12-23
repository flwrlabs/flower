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
"""Tests for connector process CLI parsing and wiring."""

import importlib
import io
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from flwr.common.constant import (
    FLWR_TASK_TOKEN_LENGTH,
    FLWR_TASK_TOKEN_STDIN_ACKNOWLEDGEMENT,
)
from flwr.supercore.cli.flwr_connector import _parse_args_run_flwr_connector
from flwr.supercore.constant import SUPERLINK_DEFAULT_CLIENT_ADDRESS

flwr_connector_module = importlib.import_module("flwr.supercore.cli.flwr_connector")
_VALID_TASK_TOKEN = "a" * (FLWR_TASK_TOKEN_LENGTH * 2)


def test_parse_flwr_connector_requires_token() -> None:
    """The connector process CLI should require a token."""
    with pytest.raises(SystemExit):
        _parse_args_run_flwr_connector().parse_args([])


def test_parse_flwr_connector_parses_tokenized_invocation() -> None:
    """The connector process CLI should parse supported flags."""
    args = _parse_args_run_flwr_connector().parse_args(
        [
            "--token",
            "test-token",
            "--insecure",
            "--parent-pid",
            "1234",
        ]
    )

    assert args.runtime_api_address == SUPERLINK_DEFAULT_CLIENT_ADDRESS
    assert args.token == "test-token"
    assert args.insecure is True
    assert args.parent_pid == 1234


def test_parse_flwr_connector_accepts_only_one_token_source() -> None:
    """The private stdin mode should be mutually exclusive with other sources."""
    parser = _parse_args_run_flwr_connector()

    assert parser.parse_args(["--token-stdin"]).token_stdin == "warm"

    with pytest.raises(SystemExit):
        parser.parse_args(["--token", "test-token", "--token-stdin"])


@pytest.mark.parametrize(
    ("flag", "expected_stdout"),
    [
        ("--token-stdin", f"{FLWR_TASK_TOKEN_STDIN_ACKNOWLEDGEMENT}\n"),
        ("--token-stdin=local", ""),
    ],
)
def test_flwr_connector_reads_stdin_token(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flag: str,
    expected_stdout: str,
) -> None:
    """Read one token and acknowledge only warm dispatch."""
    monkeypatch.setattr(sys, "argv", ["flwr-connector", flag, "--insecure"])
    with (
        io.TextIOWrapper(io.BytesIO(f"{_VALID_TASK_TOKEN}\n".encode())) as token_stdin,
        patch.object(flwr_connector_module, "restore_output"),
        patch.object(flwr_connector_module, "run_connector") as run_connector,
    ):
        monkeypatch.setattr(sys, "stdin", token_stdin)
        flwr_connector_module.flwr_connector()
        assert token_stdin.closed == (flag == "--token-stdin")

    assert capsys.readouterr().out == expected_stdout
    assert run_connector.call_args.kwargs["token"] == _VALID_TASK_TOKEN


def test_flwr_connector_parses_args_before_runtime_side_effects() -> None:
    """Argument parsing should happen before runtime side effects."""

    class _Parser:
        def parse_args(self) -> SimpleNamespace:
            """Raise a parser error before any side effects happen."""
            raise SystemExit(2)

    run_connector = Mock()

    with (
        patch.object(flwr_connector_module, "_parse_args_run_flwr_connector", _Parser),
        patch.object(flwr_connector_module, "run_connector", run_connector),
        pytest.raises(SystemExit),
    ):
        flwr_connector_module.flwr_connector()

    run_connector.assert_not_called()


def test_flwr_connector_forwards_cli_args() -> None:
    """The connector CLI should forward parsed args to the runtime."""
    args = SimpleNamespace(
        insecure=True,
        runtime_api_address="127.0.0.1:9091",
        token="test-token",
        token_stdin=None,
        root_certificates=None,
        parent_pid=321,
    )

    class _Parser:
        def parse_args(self) -> SimpleNamespace:
            """Return a fixed namespace for CLI forwarding tests."""
            return args

    restore_output = Mock()
    run_connector = Mock()

    with (
        patch.object(flwr_connector_module, "_parse_args_run_flwr_connector", _Parser),
        patch.object(flwr_connector_module, "restore_output", restore_output),
        patch.object(flwr_connector_module, "run_connector", run_connector),
    ):
        flwr_connector_module.flwr_connector()

    restore_output.assert_called_once_with()
    run_connector.assert_called_once()
    kwargs = run_connector.call_args.kwargs
    assert kwargs["runtime_api_address"] == "127.0.0.1:9091"
    assert kwargs["token"] == "test-token"
    assert kwargs["insecure"] is True
    assert kwargs["certificates"] is None
    assert kwargs["parent_pid"] == 321
