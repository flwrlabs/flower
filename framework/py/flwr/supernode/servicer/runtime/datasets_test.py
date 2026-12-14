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
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pytest

from flwr.common.constant import Status, SubStatus
from flwr.proto.runtime_pb2 import (  # pylint: disable=E0611
    CreateTaskRequest,
    GetConnectorRequest,
    PullTaskInputRequest,
)
from flwr.proto.task_pb2 import Task  # pylint: disable=E0611
from flwr.supercore.constant import TaskType
from flwr.supercore.corestate.utils_test import create_task_message
from flwr.supercore.date import now
from flwr.supercore.error import FlowerError
from flwr.supercore.object_store import ObjectStoreFactory
from flwr.supercore.run import Run, RunNotRunningException
from flwr.supernode.nodestate import NodeState, NodeStateFactory

from .datasets import bind_dataset_connector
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
    state.fetch_live_run = Mock(return_value=deepcopy(run))
    bind_dataset_connector(state, run)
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
    request = GetConnectorRequest(dataset_input="training")
    result = get_connector(request, state, connector)
    assert json.loads(result.config_json) == {"directory": "/mount/a"}
    assert state.dataset_config
    state.dataset_config.write_text("[dataset-mappings.alpha]\n")
    with pytest.raises(FlowerError):
        get_connector(request, state, connector)

    audit = (tmp_path / "site.audit.jsonl").read_text()
    assert "/mount" not in audit
    allowed, denied = map(json.loads, audit.splitlines())
    assert allowed["decision"] == "policy_matched" and allowed["dataset_id"] == "a"
    assert allowed["task_id"] == app.task_id and allowed["federation"] == "alpha"
    assert denied["decision"] == "denied"


@pytest.mark.parametrize(
    "reason",
    [
        "unavailable",
        "stopped",
        "changed-federation",
        "changed-bundle",
        "invalid-input",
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
    request = GetConnectorRequest(dataset_input="training")
    run = state.get_run(run_ids=[42])[0]
    if reason == "unavailable":
        state.fetch_live_run = Mock(side_effect=httpx.ConnectError("Fleet unavailable"))
    elif reason == "stopped":
        state.fetch_live_run = Mock(side_effect=RunNotRunningException())
    elif reason in ("changed-federation", "changed-bundle"):
        live = deepcopy(run)
        if reason == "changed-bundle":
            live.fab_hash = "other"
        else:
            live.federation_id = "beta"
        state.fetch_live_run = Mock(return_value=live)
    elif reason == "invalid-input":
        request.dataset_input = "../path"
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
    state, _, _ = tasks
    run = deepcopy(state.get_run(run_ids=[42])[0])
    run.run_id = 43
    run.federation_id = "beta"
    state.store_run(run)
    state.fetch_live_run = Mock(return_value=deepcopy(run))
    bind_dataset_connector(state, run)
    app = _start(state, 43)
    child = create_task(
        CreateTaskRequest(type=TaskType.CONNECTOR, connector_ref="dataset"), state, app
    )
    assert state.claim_task(child.task_id) and state.activate_task(child.task_id)
    connector = state.get_tasks(task_ids=[child.task_id])[0]
    result = get_connector(
        GetConnectorRequest(dataset_input="training"),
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
    request = GetConnectorRequest(dataset_input="training")
    with pytest.raises(FlowerError):
        get_connector(
            GetConnectorRequest(dataset_input="training"),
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

    # Even if a write reached the page cache, it does not claim delivery.
    assert (
        json.loads((tmp_path / "site.audit.jsonl").read_text().splitlines()[-1])[
            "decision"
        ]
        == "policy_matched"
    )


def test_connector_accepts_only_its_owner(tasks: tuple[NodeState, Task, Task]) -> None:
    """A different ClientApp in the same run cannot use this connector."""
    state, app, connector = tasks
    other = _start(state, 42)
    for sender, accepted in [(other, False), (app, True)]:
        message = create_task_message(
            sender.task_id, connector.task_id, 42, node_id=state.get_node_id()
        )
        assert state.store_task_message(message) is accepted
    assert state.finish_task(other.task_id, SubStatus.COMPLETED, "")
    assert state.get_connector_parent(connector.task_id) == app


def test_dataset_connector_requires_clientapp(
    tasks: tuple[NodeState, Task, Task],
) -> None:
    """The site binding is private to a ClientApp in the same run."""
    state, app, _ = tasks
    agent = _start(state, 42, TaskType.AGENT_APP)
    request = CreateTaskRequest(type=TaskType.CONNECTOR, connector_ref="dataset")
    with pytest.raises(FlowerError):
        create_task(request, state, agent)
    child = state.create_task(
        TaskType.CONNECTOR,
        43,
        None,
        connector_ref="dataset",
        requesting_task_id=app.task_id,
    )
    assert child is not None and state.claim_task(child) and state.activate_task(child)
    assert state.get_connector_parent(child) is None


def test_remote_stop_after_initial_run_lookup(
    tasks: tuple[NodeState, Task, Task],
) -> None:
    """Do not rely on a cached RUNNING status when a second open follows StopRun."""
    state, _, connector = tasks
    cached = state.get_run(run_ids=[42])[0]
    stopped = deepcopy(cached)
    stopped.status.status = Status.FINISHED
    lookup = Mock(side_effect=[deepcopy(cached), stopped])
    state.fetch_live_run = lookup
    request = GetConnectorRequest(dataset_input="training")
    get_connector(request, state, connector)
    with pytest.raises(FlowerError):
        get_connector(request, state, connector)
    assert lookup.call_count == 2
    assert cached.status.status == Status.RUNNING


def test_rotate_policy_symlink(
    tasks: tuple[NodeState, Task, Task], tmp_path: Path
) -> None:
    """Policy rotation applies to the next open and keeps the audit path stable."""
    state, _, connector = tasks
    assert state.dataset_config
    link = tmp_path / "active.toml"
    link.symlink_to(state.dataset_config)
    state.dataset_config = link.absolute()
    request = GetConnectorRequest(dataset_input="training")
    get_connector(request, state, connector)
    revoked = tmp_path / "revoked.toml"
    revoked.write_text("[dataset-mappings.alpha]")
    replacement = tmp_path / "replacement"
    replacement.symlink_to(revoked)
    replacement.replace(link)
    with pytest.raises(FlowerError):
        get_connector(request, state, connector)
    assert len((tmp_path / "active.audit.jsonl").read_text().splitlines()) == 2


@pytest.mark.parametrize("heartbeat_timeout", [True, False])
def test_connector_cleanup(
    tasks: tuple[NodeState, Task, Task], heartbeat_timeout: bool
) -> None:
    """A lost client cannot strand pending, claimed, or polling children."""
    state, app, connector = tasks
    req = CreateTaskRequest(type=TaskType.CONNECTOR, connector_ref="dataset")
    pending = create_task(req, state, app).task_id
    starting = create_task(req, state, app).task_id
    assert state.claim_task(starting)
    if heartbeat_timeout:
        future = now() + timedelta(days=1)
        with patch(
            "flwr.supercore.corestate.in_memory_corestate.now", return_value=future
        ):
            assert not state.get_tasks(statuses=[Status.RUNNING])
    else:
        assert state.finish_task(app.task_id, SubStatus.FAILED, "interrupted")
    for child in (pending, starting, connector.task_id):
        assert state.get_tasks(task_ids=[child])[0].status.status == Status.FINISHED
        assert not state.acknowledge_task_heartbeat(child)
        assert state.claim_task(child) is None


def test_parent_exits_during_lookup(tasks: tuple[NodeState, Task, Task]) -> None:
    """Do not release a queued grant after the owner has finished."""
    state, app, connector = tasks

    def lookup(run_id: int) -> Run:
        state.finish_task(app.task_id, SubStatus.FAILED, "interrupted")
        return state.get_run(run_ids=[run_id])[0]

    state.fetch_live_run = lookup
    with pytest.raises(FlowerError):
        get_connector(GetConnectorRequest(dataset_input="training"), state, connector)


def test_reuse_site_binding(tasks: tuple[NodeState, Task, Task]) -> None:
    """Register one connector per federation, never copying secrets into state."""
    state, _, connector = tasks
    run = deepcopy(state.get_run(run_ids=[42])[0])
    run.run_id = 123
    bind_dataset_connector(state, run)
    assert state.get_run_connector_ids(run.run_id) == [connector.connector_id]
    entries = state.get_connectors_by_ref("alpha", "dataset")
    assert len(entries) == 1 and entries[0].credentials_json == "{}"
