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


import subprocess
from typing import Any
from unittest.mock import patch

import pytest

from flwr.supercore.constant import TaskType

from .subprocess_executor import SubprocessExecutor
from .types import ExecutionSpec, LaunchResult, LaunchResultStatus


def _execution_spec(**overrides: Any) -> ExecutionSpec:
    base: dict[str, Any] = {
        "task_type": TaskType.CLIENT_APP,
        "runtime_api_address": "127.0.0.1:9094",
        "token": "token",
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
def test_launch_reports_closed_token_pipe(operation: str) -> None:
    """A buffered token write can fail when the pipe is closed."""
    with patch.object(subprocess, "Popen") as popen:
        getattr(popen.return_value.stdin, operation).side_effect = BrokenPipeError
        result = SubprocessExecutor().launch(_execution_spec())

    assert result.status == LaunchResultStatus.FAILED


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
            "--token-stdin",
            "--no-token-ack",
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
def test_launch_renders_runtime_api_task_args(
    task_type: TaskType, command: str
) -> None:
    """Test subprocess executor renders Runtime API task args."""
    with patch.object(subprocess, "Popen") as popen_mock:
        result = SubprocessExecutor().launch(_execution_spec(task_type=task_type))

    popen_mock.assert_called_once_with(
        [
            command,
            "--runtime-api-address",
            "127.0.0.1:9094",
            "--token-stdin",
            "--no-token-ack",
            "--insecure",
        ],
        stdin=subprocess.PIPE,
        stdout=None,
        stderr=None,
    )
    popen_mock.return_value.stdin.write.assert_called_once_with(b"token\n")
    assert result == LaunchResult.accepted()


def test_launch_raises_when_subprocess_cannot_start() -> None:
    """Test subprocess executor preserves Popen failure semantics."""
    with patch.object(subprocess, "Popen", side_effect=OSError("missing binary")):
        with pytest.raises(OSError, match="missing binary"):
            SubprocessExecutor().launch(_execution_spec())
