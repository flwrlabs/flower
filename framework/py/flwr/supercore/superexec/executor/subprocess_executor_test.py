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
from .types import ExecutionSpec, LaunchResultStatus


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


def test_launch_renders_insecure_clientapp_args() -> None:
    """Test subprocess executor renders insecure ClientApp args."""
    with patch.object(subprocess, "Popen") as popen_mock:
        result = SubprocessExecutor().launch(_execution_spec())

    popen_mock.assert_called_once_with(
        [
            "flwr-clientapp",
            "--runtime-api-address",
            "127.0.0.1:9094",
            "--token-stdin",
            "--insecure",
        ],
        stdin=subprocess.PIPE,
        stdout=None,
        stderr=None,
    )
    assert result.status == LaunchResultStatus.ACCEPTED
    assert result.message is None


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
        (TaskType.SERVER_APP, "flwr-serverapp"),
        (TaskType.SIMULATION, "flwr-simulation"),
        (TaskType.AGENT_APP, "flwr-agentapp"),
    ],
    ids=["serverapp", "simulation", "agentapp"],
)
def test_launch_renders_runtime_api_task_args(
    task_type: TaskType, command: str
) -> None:
    """Test subprocess executor renders Runtime API task args."""
    with patch.object(subprocess, "Popen") as popen_mock:
        SubprocessExecutor().launch(_execution_spec(task_type=task_type))

    popen_mock.assert_called_once_with(
        [
            command,
            "--runtime-api-address",
            "127.0.0.1:9094",
            "--token",
            "token",
            "--insecure",
        ],
        stdin=None,
        stdout=None,
        stderr=None,
    )


def test_early_task_exit() -> None:
    """Fail the launch if the child closes the pipe before token delivery."""
    with patch.object(subprocess, "Popen") as popen:
        popen.return_value.stdin.write.side_effect = BrokenPipeError
        result = SubprocessExecutor().launch(_execution_spec())
    assert result.status == LaunchResultStatus.FAILED


def test_connector_token_uses_stdin() -> None:
    """The process list must not reveal the credential-bearing connector token."""
    with patch.object(subprocess, "Popen") as popen:
        SubprocessExecutor().launch(_execution_spec(task_type=TaskType.CONNECTOR))
    args = popen.call_args.args[0]
    assert args[0] == "flwr-connector"
    assert "--token-stdin" in args and "token" not in args
    assert popen.call_args.kwargs["stdin"] == subprocess.PIPE
    popen.return_value.stdin.write.assert_called_once_with(b"token\n")


def test_launch_does_not_suppress_output_by_default() -> None:
    """Test subprocess executor leaves output inherited by default."""
    with patch.object(subprocess, "Popen") as popen_mock:
        SubprocessExecutor().launch(_execution_spec())

    assert popen_mock.call_args.kwargs["stdout"] is None
    assert popen_mock.call_args.kwargs["stderr"] is None


def test_launch_raises_when_subprocess_cannot_start() -> None:
    """Test subprocess executor preserves Popen failure semantics."""
    with patch.object(subprocess, "Popen", side_effect=OSError("missing binary")):
        with pytest.raises(OSError, match="missing binary"):
            SubprocessExecutor().launch(_execution_spec())
