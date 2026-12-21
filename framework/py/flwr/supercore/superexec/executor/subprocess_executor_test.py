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
"""Tests for SuperExec subprocess executor."""


import argparse
import errno
import os
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import pytest

from flwr.common.args import add_args_flwr_app_common, try_obtain_flwr_app_token
from flwr.common.constant import FLWR_TASK_TOKEN_LENGTH
from flwr.supercore.constant import TaskType

from .subprocess_executor import SubprocessExecutor
from .types import ExecutionSpec, LaunchResult, LaunchResultStatus


def _execution_spec(**overrides: Any) -> ExecutionSpec:
    base: dict[str, Any] = {
        "task_type": TaskType.CLIENT_APP,
        "runtime_api_address": "127.0.0.1:9094",
        "token": "a" * (2 * FLWR_TASK_TOKEN_LENGTH),
        "insecure": True,
        "root_certificates_path": None,
        "runtime_dependency_install": False,
        "parent_pid": None,
        "suppress_output": False,
        "task_id": 1,
    }
    base.update(overrides)
    return ExecutionSpec(**base)


@pytest.mark.parametrize("operation", ["write", "__exit__"])
@pytest.mark.parametrize(
    ("platform", "error"),
    [("posix", BrokenPipeError()), ("nt", OSError(errno.EINVAL, "closed pipe"))],
)
def test_launch_reports_closed_token_pipe(
    operation: str, platform: str, error: OSError
) -> None:
    """A buffered token write can fail when the pipe is closed."""
    with patch.object(os, "name", platform), patch.object(subprocess, "Popen") as popen:
        getattr(popen.return_value.stdin, operation).side_effect = error
        result = SubprocessExecutor().launch(_execution_spec())

    assert result.status == LaunchResultStatus.FAILED


def test_launch_propagates_unrelated_pipe_errors() -> None:
    """EINVAL only signals a closed pipe on Windows."""
    with patch.object(os, "name", "posix"), patch.object(subprocess, "Popen") as popen:
        popen.return_value.stdin.write.side_effect = OSError(errno.EINVAL, "invalid")
        with pytest.raises(OSError, match="invalid"):
            SubprocessExecutor().launch(_execution_spec())


def test_launch_renders_root_certificates_args() -> None:
    """Test subprocess executor renders root certificates args."""
    with patch.object(subprocess, "Popen") as popen_mock:
        SubprocessExecutor().launch(
            _execution_spec(
                insecure=False,
                root_certificates_path="/path/to/root.pem",
            )
        )

    popen_mock.assert_called_once_with(
        [
            "flwr-clientapp",
            "--runtime-api-address",
            "127.0.0.1:9094",
            "--token-stdin=local",
            "--root-certificates",
            "/path/to/root.pem",
        ],
        stdin=subprocess.PIPE,
        stdout=None,
        stderr=None,
    )


def test_launch_renders_runtime_dependency_install_flag() -> None:
    """Test subprocess executor renders runtime dependency installation flag."""
    with patch.object(subprocess, "Popen") as popen_mock:
        SubprocessExecutor().launch(_execution_spec(runtime_dependency_install=True))

    assert "--allow-runtime-dependency-installation" in popen_mock.call_args.args[0]


def test_launch_renders_parent_pid_flag() -> None:
    """Test subprocess executor renders subprocess parent PID flag."""
    with patch.object(subprocess, "Popen") as popen_mock:
        SubprocessExecutor().launch(_execution_spec(parent_pid=999))

    assert "--parent-pid" in popen_mock.call_args.args[0]
    assert "999" in popen_mock.call_args.args[0]


def test_launch_suppresses_output_when_requested() -> None:
    """Test subprocess executor suppresses output when requested."""
    with patch.object(subprocess, "Popen") as popen_mock:
        result = SubprocessExecutor().launch(_execution_spec(suppress_output=True))

    assert popen_mock.call_args.kwargs == {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    assert result.status == LaunchResultStatus.ACCEPTED


@pytest.mark.parametrize(
    ("task_type", "command"),
    [
        (TaskType.CLIENT_APP, "flwr-clientapp"),
        (TaskType.SERVER_APP, "flwr-serverapp"),
        (TaskType.SIMULATION, "flwr-simulation"),
        (TaskType.AGENT_APP, "flwr-agentapp"),
        (TaskType.CONNECTOR, "flwr-connector"),
    ],
    ids=["clientapp", "serverapp", "simulation", "agentapp", "connector"],
)
def test_launch_delivers_token_through_stdin(
    task_type: TaskType, command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The task reads its token from a pipe and receives usable stdin at EOF."""
    spec = _execution_spec(task_type=task_type)
    read_fd, write_fd = os.pipe()
    with (
        os.fdopen(read_fd, encoding="ascii") as reader,
        os.fdopen(write_fd, "wb") as writer,
        patch.object(subprocess, "Popen") as popen,
    ):
        popen.return_value.stdin = writer
        assert SubprocessExecutor().launch(spec) == LaunchResult.accepted()
        assert writer.closed
        assert popen.call_args.kwargs["stdin"] == subprocess.PIPE
        argv = popen.call_args.args[0]
        assert argv[0] == command
        assert spec.token not in " ".join(argv)

        parser = argparse.ArgumentParser()
        parser.add_argument("--runtime-api-address")
        add_args_flwr_app_common(parser)
        args = parser.parse_args(argv[1:])
        assert args.runtime_api_address == spec.runtime_api_address
        assert args.insecure
        monkeypatch.setattr(sys, "stdin", reader)
        assert try_obtain_flwr_app_token(args) == spec.token
        assert not sys.stdin.isatty()
        assert sys.stdin.read() == ""


def test_launch_raises_when_subprocess_cannot_start() -> None:
    """Test subprocess executor preserves Popen failure semantics."""
    with patch.object(subprocess, "Popen", side_effect=OSError("missing binary")):
        with pytest.raises(OSError, match="missing binary"):
            SubprocessExecutor().launch(_execution_spec())
