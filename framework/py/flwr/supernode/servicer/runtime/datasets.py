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
from collections.abc import Sequence
from pathlib import Path

from flwr.common.constant import Status
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    GetConnectorRequest,
    GetConnectorResponse,
)
from flwr.proto.task_pb2 import Task  # pylint: disable=E0611
from flwr.supercore.constant import TaskType
from flwr.supercore.date import now
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.run import Run
from flwr.supernode.nodestate import NodeState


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


def _authorized_sender(run: Run, senders: Sequence[Task]) -> bool:
    """Require a live federated training run and its actual bundle."""
    if not run.federation_id or not run.fab_hash or run.status.status != Status.RUNNING:
        return False
    return (
        run.primary_task_type == TaskType.SERVER_APP
        and len(senders) == 1
        and senders[0].type == TaskType.CLIENT_APP
        and senders[0].fab_hash == run.fab_hash
    )


def dataset_credentials(
    request: GetConnectorRequest, state: NodeState, task: Task
) -> GetConnectorResponse:
    """Authorize the connector's authenticated sender at the time of use."""
    path = state.dataset_config
    denied = FlowerError(
        ApiErrorCode.RUNTIME_CONNECTOR_NOT_AVAILABLE, "Dataset access unavailable."
    )
    if path is None:
        raise denied

    # Use the token's run and the Runtime-validated message source, never
    # federation names or dataset IDs supplied by App code.
    runs = state.get_run(run_ids=[task.run_id])
    run = runs[0] if runs else None
    # Log a direct attempt under the caller's own ID, ignoring forged attribution.
    is_connector = task.type == TaskType.CONNECTOR and task.connector_ref == "dataset"
    requester = request.requesting_task_id if is_connector else task.task_id
    senders = state.get_tasks(
        task_ids=[requester], run_ids=[task.run_id], statuses=[Status.RUNNING]
    )
    name = request.dataset_input
    valid_name = bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", name))
    event: dict[str, str | int] = {
        "timestamp": now().isoformat(),
        "event": "dataset.authorization",
        "node_id": state.get_node_id(),
        "run_id": task.run_id,
        "task_id": requester,
        "connector_task_id": task.task_id if is_connector else 0,
        "federation": run.federation_id if run else "",
        "fab_hash": run.fab_hash if run else "",
        "input": name if valid_name else "",
        "decision": "denied",
    }
    # Only the ClientApp for this run may receive a result. In particular,
    # reject arbitrary child tasks created by AgentApps.
    grant = None
    active_connector = is_connector and task.status.status == Status.RUNNING
    if (
        active_connector
        and run is not None
        and valid_name
        and request.HasField("requesting_task_id")
        and _authorized_sender(run, senders)
    ):
        try:
            event["dataset_id"], grant = _resolve(path, run, name)
            event["decision"] = "allowed"
        except (OSError, KeyError, TypeError, ValueError):
            # One failure shape for unknown, unauthorized and misconfigured inputs.
            pass

    # The App cannot forge this log via PushTaskEvents. Fail closed on audit I/O.
    try:
        _audit(path, event)
    except OSError:
        raise denied from None
    if grant is None:
        raise denied
    return grant
