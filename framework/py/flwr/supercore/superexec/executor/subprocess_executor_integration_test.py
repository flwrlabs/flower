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
"""Exercise Context credential inheritance through real TaskExecutor processes."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from flwr.supercore.constant import TASK_TYPE_TO_COMMAND, ExecutorType, TaskType

from .factory import get_executor
from .types import ExecutionSpec, LaunchResultStatus


@pytest.mark.parametrize("task_type", list(TaskType))
@pytest.mark.parametrize("suppress_output", [False, True])
@pytest.mark.parametrize("with_context_key", [False, True])
def test_context_credential_child_environment(  # pylint: disable=too-many-locals
    task_type: TaskType,
    suppress_output: bool,
    with_context_key: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Observe actual installed CLI startup before Runtime API or FAB execution."""
    # Instrument Python startup, never substitute the TaskExecutor executable.
    assert shutil.which(TASK_TYPE_TO_COMMAND[task_type]) is not None
    report = tmp_path / "child.json"
    synthetic_key = "context-process-integration-synthetic-only"
    key_name = "CONTEXT_DEV_API_KEY"
    if with_context_key:
        monkeypatch.setenv(key_name, synthetic_key)
    else:
        monkeypatch.delenv(key_name, raising=False)
    monkeypatch.setenv("FLOWER_PROCESS_PROBE_MARKER", "preserved")
    monkeypatch.setenv(
        "PYTHONPATH", str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", "")
    )
    (tmp_path / "sitecustomize.py").write_text(
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "if '--token-stdin=local' in sys.argv:\n"
        "    sys.stdin.buffer.readline()\n"
        f"report = Path({str(report)!r})\n"
        "payload = {\n"
        f" 'context_present': {key_name!r} in os.environ,\n"
        f" 'context_matches': os.environ.get({key_name!r}) == {synthetic_key!r},\n"
        " 'marker_preserved': os.environ.get('FLOWER_PROCESS_PROBE_MARKER') "
        "== 'preserved',\n"
        " 'command': Path(sys.argv[0]).name,\n"
        "}\n"
        "temporary = report.with_suffix('.tmp')\n"
        "temporary.write_text(json.dumps(payload), encoding='utf-8')\n"
        "temporary.replace(report)\n"
        "os._exit(0)\n",
        encoding="utf-8",
    )

    # Keep actual process handles for bounded cleanup without changing the launch.
    native_popen = subprocess.Popen
    children: list[subprocess.Popen[bytes]] = []

    def observe_process(*args: Any, **kwargs: Any) -> subprocess.Popen[bytes]:
        child = native_popen(*args, **kwargs)  # pylint: disable=consider-using-with
        children.append(child)
        return child

    executor = get_executor(ExecutorType.SUBPROCESS)
    spec = ExecutionSpec(
        task_type=task_type,
        runtime_api_address="127.0.0.1:1",
        token="synthetic-task-token",
        insecure=True,
        root_certificates_path=None,
        runtime_dependency_install=False,
        parent_pid=None,
        suppress_output=suppress_output,
        task_id=1,
    )
    try:
        with patch.object(subprocess, "Popen", side_effect=observe_process):
            result = executor.launch(spec)
        assert result.status == LaunchResultStatus.ACCEPTED
        assert len(children) == 1
        assert children[0].wait(timeout=5) == 0
        observed = json.loads(report.read_text(encoding="utf-8"))
        expected_key = with_context_key and task_type == TaskType.CONNECTOR
        assert observed["context_present"] == expected_key
        assert observed["context_matches"] == expected_key
        assert observed["marker_preserved"]
        assert observed["command"] == TASK_TYPE_TO_COMMAND[task_type]
        assert os.environ.get(key_name) == (synthetic_key if with_context_key else None)
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
        executor.close()
