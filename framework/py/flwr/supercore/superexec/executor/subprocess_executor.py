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
"""Subprocess executor for SuperExec TaskExecutor processes."""


import errno
import os
import subprocess
from typing import Any

from flwr.supercore.constant import (
    TASK_TYPE_TO_APPIO_API_ADDRESS_ARG,
    TASK_TYPE_TO_COMMAND,
    TaskType,
)

from .types import ExecutionSpec, LaunchResult


class SubprocessExecutor:
    """Run non-interactive local tasks with stdin reserved for the task token."""

    def get_eligible_capacity(
        self,
        supported_task_types: set[TaskType],
        *,
        insecure: bool = False,
        root_certificates_path: str | None = None,
    ) -> tuple[set[TaskType], set[str]]:
        """All supported task types can launch without a capacity wait."""
        del insecure, root_certificates_path
        return supported_task_types, set()

    def wait_for_capacity(
        self,
        task_type: TaskType | None = None,
        *,
        fab_hash: str | None = None,
        insecure: bool = False,
        root_certificates_path: str | None = None,
    ) -> None:
        """Return immediately because subprocess launches have no capacity gate."""
        del task_type, fab_hash, insecure, root_certificates_path

    def launch(self, spec: ExecutionSpec) -> LaunchResult:
        """Start the TaskExecutor process described by the execution spec."""
        args = [
            TASK_TYPE_TO_COMMAND[spec.task_type],
            TASK_TYPE_TO_APPIO_API_ADDRESS_ARG[spec.task_type],
            spec.runtime_api_address,
            "--token-stdin=local",
        ]

        if spec.insecure:
            args.append("--insecure")
        elif spec.root_certificates_path is not None:
            args.extend(["--root-certificates", spec.root_certificates_path])

        if spec.parent_pid is not None:
            args.extend(["--parent-pid", str(spec.parent_pid)])

        if spec.runtime_dependency_install:
            args.append("--allow-runtime-dependency-installation")

        # Keep the connector credential out of user application child environments.
        popen_kwargs: dict[str, Any] = {}
        if spec.task_type != TaskType.CONNECTOR and "CONTEXT_DEV_API_KEY" in os.environ:
            child_env = os.environ.copy()
            child_env.pop("CONTEXT_DEV_API_KEY")
            popen_kwargs["env"] = child_env

        # Keep credentials out of the command line and close the pipe after
        # one token, without waiting for the task to finish.
        output = subprocess.DEVNULL if spec.suppress_output else None
        process = subprocess.Popen(  # pylint: disable=consider-using-with
            args, stdin=subprocess.PIPE, stdout=output, stderr=output, **popen_kwargs
        )
        assert process.stdin is not None
        try:
            with process.stdin:
                process.stdin.write(f"{spec.token}\n".encode("ascii"))
        except OSError as err:
            # Windows can report a closed pipe as EINVAL on write or flush.
            if isinstance(err, BrokenPipeError) or (
                os.name == "nt" and err.errno == errno.EINVAL
            ):
                return LaunchResult.failed("Task closed its token pipe early.")
            raise

        return LaunchResult.accepted()

    def close(self) -> None:
        """Release executor-owned resources during SuperExec shutdown."""

    def reconcile(self) -> None:
        """Local subprocess execution has no pool to maintain."""
