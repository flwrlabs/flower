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
"""Authorize a dataset input against SuperNode-owned policy."""

from __future__ import annotations

import json
import os
import re
import tomllib
from logging import ERROR
from pathlib import Path

import httpx

from flwr.common.constant import Status
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    GetConnectorRequest,
    GetConnectorResponse,
)
from flwr.proto.task_pb2 import Task  # pylint: disable=E0611
from flwr.supercore import log
from flwr.supercore.constant import TaskType
from flwr.supercore.date import now
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.run import Run, RunNotRunningException
from flwr.supernode.nodestate import NodeState


def bind_dataset_connector(state: NodeState, run: Run) -> None:
    """Bind one credential-free site connector per federation to each training run."""
    if (
        state.dataset_config is None
        or not run.federation_id
        or run.primary_task_type != TaskType.SERVER_APP
        or run.agent_id is not None
    ):
        return
    # The Fleet receive loop is the sole writer. Store no inventory or secrets
    # on the run. Resolve the mapping from current policy only at open time.
    connectors = state.get_connectors_by_ref(run.federation_id, "dataset")
    if not connectors:
        connector_id = state.create_connector(
            run.federation_id, "dataset", "{}", "{}", "site"
        )
    elif len(connectors) == 1:
        connector_id = connectors[0].connector_id
    else:
        connector_id = None
    if connector_id is None or not state.bind_connectors_to_run(
        run.run_id, [connector_id]
    ):
        log(ERROR, "Could not bind the dataset connector to run %d.", run.run_id)


def _resolve(path: Path, run: Run, name: str) -> tuple[str, GetConnectorResponse]:
    """Load only the mapped entry. Inventory entries alone grant no access."""
    with path.open("rb") as stream:
        policy = tomllib.load(stream)
    dataset_id = policy["dataset-mappings"][run.federation_id][name]
    entry = policy["datasets"][dataset_id]
    if not isinstance(entry, dict) or not dataset_id:
        raise ValueError
    # Sites can restrict sensitive inputs to specific reviewed App bundles.
    hashes = entry.pop("fab-hashes", None)
    if hashes is not None and (
        not isinstance(hashes, list) or run.fab_hash not in hashes
    ):
        raise ValueError

    # A mount must already be isolated by the operator. Remote storage keys
    # stay at the service. Only its connector receives the service token.
    credentials = {}
    if set(entry) == {"source"} and Path(entry["source"]).is_absolute():
        config = {"directory": entry["source"]}
    elif set(entry) == {"service", "token-file", "download-host"}:
        token = (
            (path.parent / entry.pop("token-file")).read_text(encoding="utf-8").strip()
        )
        if not token:
            raise ValueError
        credentials = {"token": token}
        config = {"dataset": dataset_id, **entry}
    else:
        raise ValueError
    return dataset_id, GetConnectorResponse(
        connector_ref="dataset",
        credentials_json=json.dumps(credentials),
        config_json=json.dumps(config),
    )


def _audit(path: Path, event: dict[str, str | int]) -> None:
    """Append each decision in one write before releasing a grant."""
    record = (json.dumps(event) + "\n").encode()
    flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path.with_suffix(".audit.jsonl"), flags, 0o600)
    try:
        if os.write(fd, record) != len(record):
            raise OSError("Incomplete audit record")
        os.fsync(fd)
    finally:
        os.close(fd)


def _check_live_run(state: NodeState, run: Run, parent: Task) -> None:
    """Confirm current membership and run status with Fleet before every grant."""
    fetch = state.fetch_live_run
    if (
        fetch is None
        or not run.federation_id
        or not run.fab_hash
        or parent.fab_hash != run.fab_hash
    ):
        raise ValueError
    live = fetch(run.run_id)
    if (
        live.run_id != run.run_id
        or live.status.status != Status.RUNNING
        or live.primary_task_type != TaskType.SERVER_APP
        or live.federation_id != run.federation_id
        or live.fab_hash != run.fab_hash
    ):
        raise ValueError


def dataset_credentials(
    request: GetConnectorRequest, state: NodeState, task: Task
) -> GetConnectorResponse:
    """Resolve the task's authenticated owner and audit policy before disclosure."""
    path = state.dataset_config
    denied = FlowerError(
        ApiErrorCode.RUNTIME_CONNECTOR_NOT_AVAILABLE, "Dataset access unavailable."
    )
    if path is None:
        raise denied

    runs = state.get_run(run_ids=[task.run_id])
    run = runs[0] if runs else None
    is_connector = task.type == TaskType.CONNECTOR and task.connector_ref == "dataset"
    parent = state.get_connector_parent(task.task_id) if is_connector else None
    name = request.dataset_input
    valid_name = bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", name))
    event: dict[str, str | int] = {
        "timestamp": now().isoformat(),
        "event": "dataset.authorization",
        "node_id": state.get_node_id(),
        "run_id": task.run_id,
        "task_id": parent.task_id if parent else task.task_id,
        "connector_task_id": task.task_id if is_connector else 0,
        "federation": run.federation_id if run else "",
        "fab_hash": run.fab_hash if run else "",
        "input": name if valid_name else "",
        "decision": "denied",
    }
    grant = None
    if run and parent and valid_name and run.status.status == Status.RUNNING:
        try:
            _check_live_run(state, run, parent)
            event["dataset_id"], grant = _resolve(path, run, name)
            # A durable policy match is a prerequisite for issuance. It never
            # asserts that the credential was delivered or the data was read.
            event["decision"] = "policy_matched"
        except (
            OSError,
            KeyError,
            TypeError,
            ValueError,
            httpx.HTTPError,
            FlowerError,
            RunNotRunningException,
            RuntimeError,
        ):
            # Use one public failure shape for unavailable and unauthorized inputs.
            pass

    try:
        _audit(path, event)
    except OSError:
        log(ERROR, "Dataset audit failed for task %d. Access blocked.", task.task_id)
        raise denied from None
    # A parent may finish while Fleet or the disk is slow. Do not keep locks
    # across network calls or fsync.
    if grant is None or state.get_connector_parent(task.task_id) is None:
        raise denied
    return grant
