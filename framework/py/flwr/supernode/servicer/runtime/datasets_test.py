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
"""Exercise dataset decisions with real SuperNode tasks and operator policy."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from flwr.common.constant import Status, SubStatus
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    CreateTaskRequest,
    GetConnectorRequest,
    PullTaskInputRequest,
)
from flwr.proto.task_pb2 import Task  # pylint: disable=E0611
from flwr.supercore.constant import TaskType
from flwr.supercore.error import FlowerError
from flwr.supercore.object_store import ObjectStoreFactory
from flwr.supercore.run import Run
from flwr.supernode.nodestate import NodeState, NodeStateFactory

from .runtime_handlers import create_task, get_connector, pull_task_input


def _start(state: NodeState, run_id: int, kind: TaskType = TaskType.CLIENT_APP) -> Task:
    task_id = state.create_task(kind, run_id, None, fab_hash="bundle")
    assert task_id is not None
    assert state.claim_task(task_id)
    assert state.activate_task(task_id)
    return state.get_tasks(task_ids=[task_id])[0]


@pytest.fixture(name="tasks")
def _tasks(tmp_path: Path) -> tuple[NodeState, Task, Task]:
    """Create two live tasks bound to a site and its federated run."""
    state = NodeStateFactory(ObjectStoreFactory()).state()
    state.set_node_id(123)
    state.dataset_config = tmp_path / "site.toml"
    state.dataset_config.write_text(
        '[datasets.a]\nsource="/mount/a"\nfab-hashes=["bundle"]\n'
        '[datasets.b]\nsource="/mount/b"\n'
        '[dataset-mappings.alpha]\ntraining="a"\n'
        '[dataset-mappings.beta]\ntraining="b"\n'
    )
    run = Run.create_empty(42)
    run.status.status = Status.RUNNING
    run.federation_id = "alpha"
    run.fab_hash = "bundle"
    state.store_run(run)
    app = _start(state, 42)
    child = create_task(
        CreateTaskRequest(type=TaskType.CONNECTOR, connector_ref="dataset"), state, app
    )
    assert state.claim_task(child.task_id)
    connector = state.get_tasks(task_ids=[child.task_id])[0]
    identity = pull_task_input(PullTaskInputRequest(), state, connector)
    assert identity.connector_ref == "dataset" and not identity.HasField("fab")
    assert not identity.context.node_config
    return state, app, state.get_tasks(task_ids=[child.task_id])[0]


def test_resolve_and_revoke(
    tasks: tuple[NodeState, Task, Task], tmp_path: Path
) -> None:
    """Reread live policy and persist redacted decisions before releasing access."""
    state, app, connector = tasks
    request = GetConnectorRequest(
        requesting_task_id=app.task_id, dataset_input="training"
    )
    result = get_connector(request, state, connector)
    assert json.loads(result.config_json) == {"directory": "/mount/a"}
    assert state.dataset_config
    state.dataset_config.write_text("[dataset-mappings.alpha]\n")
    with pytest.raises(FlowerError):
        get_connector(request, state, connector)

    audit = (tmp_path / "site.audit.jsonl").read_text()
    assert "/mount" not in audit
    allowed, denied = map(json.loads, audit.splitlines())
    assert allowed["decision"] == "allowed" and allowed["dataset_id"] == "a"
    assert allowed["task_id"] == app.task_id and allowed["federation"] == "alpha"
    assert denied["decision"] == "denied"


@pytest.mark.parametrize(
    "reason",
    [
        "absent",
        "wrong-run",
        "agent",
        "finished",
        "bundle",
        "unmapped",
        "inactive",
        "no-audit",
    ],
)
def test_fail_closed(tasks: tuple[NodeState, Task, Task], reason: str) -> None:
    """Only a running authorized requester can obtain a recorded grant."""
    state, app, connector = tasks
    request = GetConnectorRequest(
        requesting_task_id=app.task_id, dataset_input="training"
    )
    run = state.get_run(run_ids=[42])[0]
    if reason == "absent":
        request.ClearField("requesting_task_id")
    elif reason == "wrong-run":
        request.requesting_task_id = _start(state, 43).task_id
    elif reason == "agent":
        request.requesting_task_id = _start(state, 42, TaskType.AGENT_APP).task_id
    elif reason == "finished":
        state.finish_task(app.task_id, SubStatus.COMPLETED, "")
    elif reason == "bundle":
        assert state.dataset_config
        state.dataset_config.write_text(
            state.dataset_config.read_text().replace("bundle", "other")
        )
    elif reason == "unmapped":
        request.dataset_input = "b"
    elif reason == "inactive":
        run.status.status = Status.FINISHED
        state.store_run(run)
    elif reason == "no-audit":
        assert state.dataset_config
        state.dataset_config.with_suffix(".audit.jsonl").mkdir()

    with pytest.raises(FlowerError, match="Dataset access unavailable"):
        get_connector(request, state, connector)


def test_federation_mapping(tasks: tuple[NodeState, Task, Task]) -> None:
    """A different federation resolves the same input to its own dataset."""
    state, app, connector = tasks
    run = state.get_run(run_ids=[42])[0]
    run.federation_id = "beta"
    state.store_run(run)
    result = get_connector(
        GetConnectorRequest(requesting_task_id=app.task_id, dataset_input="training"),
        state,
        connector,
    )
    assert json.loads(result.config_json) == {"directory": "/mount/b"}


def test_credentials_are_connector_only(
    tasks: tuple[NodeState, Task, Task], tmp_path: Path
) -> None:
    """A raw App request cannot retrieve the token or substitute a different tool."""
    state, app, connector = tasks
    assert state.dataset_config
    state.dataset_config.write_text(
        '[dataset-mappings.alpha]\ntraining="remote"\n[datasets.remote]\n'
        'service="https://service.test/open"\ndownload-host="bucket.test"\n'
        'token-file="key"\n'
    )
    (tmp_path / "key").write_text("private-key")
    request = GetConnectorRequest(
        requesting_task_id=app.task_id, dataset_input="training"
    )
    with pytest.raises(FlowerError):
        get_connector(
            GetConnectorRequest(requesting_task_id=1, dataset_input="training"),
            state,
            app,
        )
    denied = json.loads((tmp_path / "site.audit.jsonl").read_text())
    assert denied["decision"] == "denied" and denied["task_id"] == app.task_id
    with pytest.raises(FlowerError):
        create_task(
            CreateTaskRequest(type=TaskType.CONNECTOR, connector_ref="filesystem"),
            state,
            app,
        )
    grant = get_connector(request, state, connector)
    assert json.loads(grant.credentials_json) == {"token": "private-key"}
    assert "private-key" not in grant.config_json
    assert "private-key" not in (tmp_path / "site.audit.jsonl").read_text()
    with patch("os.fsync", side_effect=OSError):
        with pytest.raises(FlowerError):
            get_connector(request, state, connector)
