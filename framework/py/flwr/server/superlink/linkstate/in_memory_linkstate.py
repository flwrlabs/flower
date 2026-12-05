# Copyright 2025 Flower Labs GmbH. All Rights Reserved.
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
"""In-memory LinkState implementation."""


import threading
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from logging import ERROR
from typing import Literal, cast
from uuid import UUID

from flwr.app import Message
from flwr.app.user_config import UserConfig
from flwr.common.constant import (
    HEARTBEAT_PATIENCE,
    NODE_ID_NUM_BYTES,
    RUN_ID_NUM_BYTES,
    SUPERLINK_NODE_ID,
    TASK_ID_NUM_BYTES,
    Status,
    SubStatus,
)
from flwr.common.serde import run_to_proto
from flwr.proto.control_pb2 import Agent  # pylint: disable=E0611
from flwr.proto.federation_config_pb2 import SimulationConfig  # pylint: disable=E0611
from flwr.proto.message_pb2 import ObjectTree  # pylint: disable=E0611
from flwr.proto.node_pb2 import NodeInfo  # pylint: disable=E0611
from flwr.proto.space_pb2 import SpaceParticipant  # pylint: disable=E0611
from flwr.proto.task_pb2 import Task, TaskEvent, TaskStatus  # pylint: disable=E0611
from flwr.server.superlink.linkstate.linkstate import LinkState
from flwr.supercore import log
from flwr.supercore.constant import EventType, NodeStatus, TaskType
from flwr.supercore.corestate.in_memory_corestate import InMemoryCoreState
from flwr.supercore.corestate.utils import validate_task_event_data
from flwr.supercore.date import now
from flwr.supercore.object_store.object_store import ObjectStore
from flwr.supercore.run import Run, RunStatus
from flwr.supercore.utils import parse_app_spec, uint64_to_int64
from flwr.superlink.federation import FederationManager

from .utils import (
    create_user_prompt_message,
    generate_rand_int_from_bytes,
    validate_run_scope,
)


@dataclass
class RunRecord:  # pylint: disable=R0902
    """The record of a specific run, including its status and timestamps."""

    run: Run
    federation_config: SimulationConfig | None = None
    space_id: str | None = None
    logs: list[tuple[float, str]] = field(default_factory=list)
    usage_reported_at: str = ""
    log_lock: threading.Lock = field(default_factory=threading.Lock)
    lock: threading.RLock = field(default_factory=threading.RLock)


class InMemoryLinkState(LinkState, InMemoryCoreState):  # pylint: disable=R0902,R0904
    """In-memory LinkState implementation."""

    def __init__(
        self, federation_manager: FederationManager, object_store: ObjectStore
    ) -> None:
        super().__init__(object_store)

        # Map node_id to NodeInfo
        self.nodes: dict[int, NodeInfo] = {}
        self.node_public_key_to_node_id: dict[bytes, int] = {}
        self.owner_to_node_ids: dict[str, set[int]] = {}  # Quick lookup

        # Map run_id to RunRecord
        self.run_ids: dict[int, RunRecord] = {}

        # Map flwr_aid to run_ids for O(1) reverse index lookup
        self.flwr_aid_to_run_ids: dict[str, set[int]] = defaultdict(set)

        self.node_public_keys: set[bytes] = set()

        self.lock = threading.RLock()
        federation_manager.linkstate = self
        self._federation_manager = federation_manager

    def _store_task_lifecycle_event(self, event_type: str, task: Task) -> None:
        """Publish terminal agent activity through the configured notifier."""
        super()._store_task_lifecycle_event(event_type, task)
        if notification := self._agent_activity_notification(task):
            self._notifier.create_notification(notification)

    def _get_agent_activity_owner(self, task: Task) -> tuple[str, UUID] | None:
        """Read notification metadata without running global claim cleanup."""
        with self.lock:
            record = self.run_ids.get(task.run_id)
            if (
                record is None
                or record.run.primary_task_id != task.task_id
                or record.run.agent_id is None
            ):
                return None
            return record.run.flwr_aid, record.run.agent_id

    @property
    def federation_manager(self) -> FederationManager:
        """Get the FederationManager instance."""
        return self._federation_manager

    def _get_run(self, run_id: int) -> Run:
        """Return run metadata with lifecycle fields from its primary task."""
        record = self.run_ids[run_id]
        run = record.run
        task = self.task_store[cast(int, run.primary_task_id)]
        return replace(
            run,
            space_id=record.space_id,
            pending_at=task.pending_at,
            starting_at=task.starting_at,
            running_at=task.running_at,
            finished_at=task.finished_at,
            status=RunStatus(
                status=task.status.status,
                sub_status=task.status.sub_status,
                details=task.status.details,
            ),
        )

    def _is_primary_task(self, task_id: int) -> bool:
        """Return True if the task is the primary task of its run."""
        task = self.task_store.get(task_id)
        if task is None:
            return False
        return self.run_ids[task.run_id].run.primary_task_id == task_id

    def _get_run_ids_for_space(self, space_id: str) -> Sequence[int]:
        """Return IDs of runs associated with the given space."""
        with self.lock:
            return [
                run_id
                for run_id, record in self.run_ids.items()
                if record.space_id == space_id
            ]

    def store_message_and_object_tree(
        self, message: Message, object_tree: ObjectTree, session_id: str
    ) -> tuple[bool, list[str]]:
        """Store a Message and preregister its ObjectTree."""
        # Policy lookups must precede these locks, including during run creation.
        if not self._check_message_policy([message])[0]:
            return False, []
        with self._lock_object_push_sessions, self.lock_message_store:
            if not InMemoryCoreState.store_messages(self, [message])[0]:
                return False, []

            if self.message_store[message.metadata.message_id].message is None:
                return True, []

            missing_objects = self.preregister_object_tree(object_tree, session_id)
            return True, missing_objects

    def stop_run(self, run_id: int) -> bool:
        """Stop a run and clean up its messages and objects."""
        # Check if the run exists
        run_record = self.run_ids.get(run_id)
        if run_record is None:
            return False

        # Stop the run's primary task, which will cascade to stop all its tasks
        primary_task_id = cast(int, run_record.run.primary_task_id)
        if not self.finish_task(primary_task_id, SubStatus.STOPPED, ""):
            return False

        self.cleanup_run(run_id)
        return True

    def create_node(  # pylint: disable=too-many-arguments
        self,
        owner_aid: str,
        owner_name: str,
        public_key: bytes,
        heartbeat_interval: float,
        *,
        location: str | None = None,
        name: str | None = None,
    ) -> int:
        """Create, store in the link state, and return `node_id`."""
        # Sample a random int64 as node_id
        node_id = generate_rand_int_from_bytes(
            NODE_ID_NUM_BYTES, exclude={SUPERLINK_NODE_ID, 0}
        )

        with self.lock:
            if node_id in self.nodes:
                log(ERROR, "Unexpected node registration failure.")
                return 0
            if public_key in self.node_public_key_to_node_id:
                raise ValueError("Public key already in use")

            # The node is not activated upon creation
            self.nodes[node_id] = NodeInfo(
                node_id=node_id,
                owner_aid=owner_aid,
                owner_name=owner_name,
                status=NodeStatus.REGISTERED,
                registered_at=now().isoformat(),
                last_activated_at=None,
                last_deactivated_at=None,
                unregistered_at=None,
                online_until=None,
                heartbeat_interval=heartbeat_interval,
                public_key=public_key,
                location=location,
                name=name,
            )
            self.node_public_key_to_node_id[public_key] = node_id
            self.owner_to_node_ids.setdefault(owner_aid, set()).add(node_id)
            return node_id

    def delete_node(self, owner_aid: str, node_id: int) -> None:
        """Delete a node."""
        with self.lock:
            if (
                not (node := self.nodes.get(node_id))
                or node.status == NodeStatus.UNREGISTERED
                or owner_aid != self.nodes[node_id].owner_aid
            ):
                raise ValueError(
                    f"Node ID {node_id} already unregistered, not found or "
                    "the request was unauthorized."
                )

            node.status = NodeStatus.UNREGISTERED
            current = now()
            node.unregistered_at = current.isoformat()
            # Set online_until to current timestamp on deletion, if it is in the future
            node.online_until = min(node.online_until, current.timestamp())

    def activate_node(self, node_id: int, heartbeat_interval: float) -> bool:
        """Activate the node with the specified `node_id`."""
        with self.lock:
            self._check_and_tag_offline_nodes(node_ids=[node_id])

            # Check if the node exists
            if not (node := self.nodes.get(node_id)):
                return False

            # Only activate if the node is currently registered or offline
            current_dt = now()
            if node.status in (NodeStatus.REGISTERED, NodeStatus.OFFLINE):
                node.status = NodeStatus.ONLINE
                node.last_activated_at = current_dt.isoformat()
                node.online_until = (
                    current_dt.timestamp() + HEARTBEAT_PATIENCE * heartbeat_interval
                )
                node.heartbeat_interval = heartbeat_interval
                return True
            return False

    def deactivate_node(self, node_id: int) -> bool:
        """Deactivate the node with the specified `node_id`."""
        with self.lock:
            self._check_and_tag_offline_nodes(node_ids=[node_id])

            # Check if the node exists
            if not (node := self.nodes.get(node_id)):
                return False

            # Only deactivate if the node is currently online
            current_dt = now()
            if node.status == NodeStatus.ONLINE:
                node.status = NodeStatus.OFFLINE
                node.last_deactivated_at = current_dt.isoformat()

                # Set online_until to current timestamp
                node.online_until = current_dt.timestamp()
                return True
            return False

    def get_nodes(self, run_id: int) -> set[int]:
        """Return all available nodes.

        Constraints
        -----------
        If the provided `run_id` does not exist or has no matching nodes,
        an empty `Set` MUST be returned.
        """
        with self.lock:
            if run_id not in self.run_ids:
                return set()
            if self.run_ids[run_id].space_id is not None:
                return set()
            federation_id = self.run_ids[run_id].run.federation_id
            node_ids = {
                node.node_id
                for node in self.get_node_info(statuses=[NodeStatus.ONLINE])
            }
            return self.federation_manager.filter_nodes(node_ids, federation_id)

    def get_node_info(
        self,
        *,
        node_ids: Sequence[int] | None = None,
        owner_aids: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
    ) -> Sequence[NodeInfo]:
        """Retrieve information about nodes based on the specified filters."""
        with self.lock:
            self._check_and_tag_offline_nodes()
            result = []
            for node_id in self.nodes.keys() if node_ids is None else node_ids:
                if (node := self.nodes.get(node_id)) is None:
                    continue
                if owner_aids is not None and node.owner_aid not in owner_aids:
                    continue
                if statuses is not None and node.status not in statuses:
                    continue
                result.append(node)
            return result

    def _check_and_tag_offline_nodes(self, node_ids: list[int] | None = None) -> None:
        with self.lock:
            # Set all nodes of "online" status to "offline" if they've offline
            current_ts = now().timestamp()
            for node_id in node_ids or self.nodes.keys():
                if (node := self.nodes.get(node_id)) is None:
                    continue
                if node.status == NodeStatus.ONLINE:
                    if node.online_until <= current_ts:
                        node.status = NodeStatus.OFFLINE
                        node.last_deactivated_at = datetime.fromtimestamp(
                            node.online_until, tz=UTC
                        ).isoformat()

    def get_node_id_by_public_key(self, public_key: bytes) -> int | None:
        """Get `node_id` for the specified `public_key` if it exists and is not
        deleted."""
        with self.lock:
            node_id = self.node_public_key_to_node_id.get(public_key)

            if node_id is None:
                return None

            node_info = self.nodes[node_id]
            if node_info.status == NodeStatus.UNREGISTERED:
                return None
            return node_id

    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    def create_run(  # pylint: disable=too-many-branches
        self,
        fab_id: str | None,
        fab_version: str | None,
        fab_hash: str | None,
        override_config: UserConfig,
        federation_id: str | None,
        federation_config: SimulationConfig | None,
        flwr_aid: str | None,
        primary_task_type: str,
        series_id: int | None = None,
        series_description: str | None = None,
        connector_ids: Sequence[int] = (),
        initial_task_event: TaskEvent | None = None,
        user_prompt: str | None = None,
        space_id: str | None = None,
        agent_id: UUID | None = None,
        trigger_item_id: int | None = None,
    ) -> int:
        """Create a new run."""
        validate_run_scope(
            federation_id=federation_id,
            space_id=space_id,
            series_id=series_id,
            federation_config=federation_config,
            series_description=series_description,
            connector_ids=connector_ids,
            primary_task_type=primary_task_type,
            agent_id=agent_id,
        )
        if initial_task_event is not None:
            try:
                validate_task_event_data(initial_task_event.data)
            except ValueError:
                return 0
        with (
            self.lock_task_store,
            self.lock,
            self.lock_task_event_store,
            self.lock_space_store,
            self.lock_agent_store,
        ):
            if space_id is not None and space_id not in self.space_store:
                return 0
            if space_id is not None and agent_id is not None:
                self._cleanup_expired_task_tokens_locked()
                space = self.space_store[space_id]
                if (
                    agent_id in self.deleted_agent_store
                    or SpaceParticipant(agent_id=str(agent_id))
                    not in space.participants
                    or self._agent_has_open_run(space_id, agent_id)
                ):
                    return 0
                flwr_aid, agent = next(
                    (owner, agents[agent_id])
                    for owner, agents in self.agent_store.items()
                    if agent_id in agents
                )
                app_id, version = parse_app_spec(agent.config.app_spec)
                if app_id != f"@{fab_id}" or (version and version != fab_version):
                    return 0
                if not fab_hash or self.get_fab(fab_hash) is None:
                    raise ValueError("The resolved AgentApp FAB must be stored first.")
            run_id = generate_rand_int_from_bytes(
                RUN_ID_NUM_BYTES,
                exclude=set(self.run_ids),
            )
            task_id = generate_rand_int_from_bytes(
                TASK_ID_NUM_BYTES,
                exclude=set(self.task_store),
            )
            current = now().isoformat()
            resolved_series_id: int | None = None
            if space_id is None:
                assert federation_id is not None
                resolved_series_id = self.store_run_in_series(
                    run_id=run_id,
                    federation_id=federation_id,
                    is_agent=primary_task_type == TaskType.AGENT_APP,
                    series_id=series_id,
                    description=series_description,
                )
                if resolved_series_id is None:
                    log(ERROR, "Unexpected run series membership failure.")
                    return 0
                self._refresh_run_series_context(run_id, resolved_series_id)
            run_record = RunRecord(
                run=Run(
                    run_id=run_id,
                    fab_id=fab_id if fab_id else "",
                    fab_version=fab_version if fab_version else "",
                    fab_hash=fab_hash if fab_hash else "",
                    override_config=override_config,
                    pending_at="",
                    starting_at="",
                    running_at="",
                    finished_at="",
                    status=RunStatus(
                        status=Status.PENDING,
                        sub_status="",
                        details="",
                    ),
                    flwr_aid=flwr_aid if flwr_aid else "",
                    federation_id=federation_id or "",
                    primary_task_id=task_id,
                    bytes_sent=0,
                    bytes_recv=0,
                    clientapp_runtime=0.0,
                    primary_task_type=primary_task_type,
                    series_id=resolved_series_id or 0,
                    agent_id=agent_id,
                    trigger_item_id=trigger_item_id,
                ),
                federation_config=federation_config,
                space_id=space_id,
            )
            self.run_ids[run_id] = run_record
            # Add run_id to the flwr_aid_to_run_ids mapping if flwr_aid is provided
            if flwr_aid:
                self.flwr_aid_to_run_ids[flwr_aid].add(run_id)

            self.task_store[task_id] = Task(
                task_id=task_id,
                type=primary_task_type,
                run_id=run_id,
                space_id=space_id or "",
                status=TaskStatus(
                    status=Status.PENDING,
                    sub_status="",
                    details="",
                ),
                pending_at=current,
                fab_hash=fab_hash,
                model_ref=None,
                connector_ref=None,
            )
            if primary_task_type == TaskType.AGENT_APP and user_prompt is not None:
                message = create_user_prompt_message(run_id, user_prompt)
                self.store_messages([message])
                self._store_generated_message(message)
            if initial_task_event is not None:
                initial_task_event.id = self._next_task_event_id
                initial_task_event.timestamp = current
                initial_task_event.run_id = run_id
                initial_task_event.task_id = task_id
                self.task_event_store.setdefault(run_id, []).append(initial_task_event)
                self._next_task_event_id += 1
            self.bind_connectors_to_run(
                run_id=run_id,
                connector_ids=connector_ids,
            )

            if space_id is not None:
                self.store_event(
                    EventType.RUN_CREATED,
                    run_to_proto(self._get_run(run_id)),
                    space_id=space_id,
                )
                self.store_event(
                    EventType.TASK_CREATED,
                    self.task_store[task_id],
                    space_id=space_id,
                )
            return run_id

    def _agent_has_open_run(self, space_id: str, agent_id: UUID) -> bool:
        """Check for an unfinished primary Task while state locks are held."""
        return any(
            record.space_id == space_id
            and record.run.agent_id == agent_id
            and self.task_store[cast(int, record.run.primary_task_id)].status.status
            != Status.FINISHED
            for record in self.run_ids.values()
        )

    def get_agent_run_candidates(
        self, *, limit: int | None = None
    ) -> Sequence[tuple[str, Agent, int]]:
        """Find participating agents with unread items and no open Run."""
        if limit is not None and limit <= 0:
            return []
        with (
            self.lock_task_store,
            self.lock,
            self.lock_space_store,
            self.lock_agent_store,
        ):
            self._cleanup_expired_task_tokens_locked()
            agents = {
                agent_id: agent
                for owned in self.agent_store.values()
                for agent_id, agent in owned.items()
                if agent_id not in self.deleted_agent_store
            }
            candidates = []
            for space_id, space in self.space_store.items():
                for member in space.participants:
                    if not member.agent_id:
                        continue
                    agent_id = UUID(member.agent_id)
                    if agent_id not in agents or self._agent_has_open_run(
                        space_id, agent_id
                    ):
                        continue
                    cursor = self.space_participant_item_cursors.get(
                        (space_id, agent_id), 0
                    )
                    trigger_item_id = next(
                        (
                            item.id
                            for item in self.space_item_store[space_id]
                            if item.id > cursor
                            and item.author.agent_id != member.agent_id
                        ),
                        None,
                    )
                    if trigger_item_id is not None:
                        candidates.append((space_id, agents[agent_id], trigger_item_id))
                        if limit is not None and len(candidates) == limit:
                            return candidates
            return candidates

    def get_run(
        self,
        *,
        run_ids: Sequence[int] | None = None,
        space_ids: Sequence[str] | None = None,
        agent_ids: Sequence[UUID] | None = None,
        statuses: Sequence[str] | None = None,
        flwr_aids: Sequence[str] | None = None,
        federation_ids: Sequence[str | None] | None = None,
        order_by: Literal["pending_at"] | None = None,
        ascending: bool = True,
        limit: int | None = None,
        skip: int = 0,
    ) -> Sequence[Run]:
        """Retrieve information about runs based on the specified filters."""
        with self.lock_task_store:
            self._cleanup_expired_task_tokens_locked()

        with self.lock:
            # Build candidate set and apply each filter as an AND condition.
            matched_run_ids = set(self.run_ids.keys())

            # Filter by run_ids
            if run_ids is not None:
                if not run_ids:
                    return []
                matched_run_ids &= set(run_ids)

            if space_ids is not None:
                space_id_set = set(space_ids)
                matched_run_ids &= {
                    run_id
                    for run_id in matched_run_ids
                    if self.run_ids[run_id].space_id in space_id_set
                }

            if agent_ids is not None:
                agent_id_set = set(agent_ids)
                matched_run_ids &= {
                    run_id
                    for run_id in matched_run_ids
                    if self.run_ids[run_id].run.agent_id in agent_id_set
                }

            # Filter by statuses
            if statuses is not None:
                if not statuses:
                    return []
                status_set = set(statuses)
                matched_run_ids &= {
                    run_id
                    for run_id in matched_run_ids
                    if self._get_run(run_id).status.status in status_set
                }

            # Filter by Flower Account IDs
            if flwr_aids is not None:
                if not flwr_aids:
                    return []
                aid_matched: set[int] = set()
                for flwr_aid in flwr_aids:
                    aid_matched |= self.flwr_aid_to_run_ids.get(flwr_aid, set())
                matched_run_ids &= aid_matched

            # Filter by federation IDs
            if federation_ids is not None:
                if not federation_ids:
                    return []
                federation_id_set = set(federation_ids)
                # Returned Run objects use an empty string for absent federation IDs.
                # Inspect the stored scope to identify Space runs.
                matched_run_ids &= {
                    run_id
                    for run_id in matched_run_ids
                    if self.run_ids[run_id].run.federation_id in federation_id_set
                    or (
                        None in federation_id_set
                        and self.run_ids[run_id].space_id is not None
                    )
                }

            runs = [self._get_run(run_id) for run_id in matched_run_ids]

            if order_by is not None:
                runs = sorted(
                    runs,
                    key=lambda run: (run.pending_at, uint64_to_int64(run.run_id)),
                    reverse=not ascending,
                )

            runs = runs[skip : skip + limit if limit is not None else None]

            return runs

    def get_federation_config(self, run_id: int) -> SimulationConfig | None:
        """Get the resolved federation configuration for the specified `run_id`."""
        with self.lock:
            if run_id not in self.run_ids:
                log(ERROR, "`run_id` invalid for fetching resolved federation config")
                return None
            return self.run_ids[run_id].federation_config

    def get_run_status(self, run_ids: set[int]) -> dict[int, RunStatus]:
        """Retrieve the statuses for the specified runs."""
        with self.lock_task_store:
            self._cleanup_expired_task_tokens_locked()

        with self.lock:
            return {
                run_id: self._get_run(run_id).status
                for run_id in set(run_ids)
                if run_id in self.run_ids
            }

    def _finish_run_tasks(
        self, run_primary_pairs: list[tuple[int, int]], sub_status: str, details: str
    ) -> None:
        """Finish all unfinished tasks of the run for the given run/primary-task pairs.

        Each task's ``finished_at`` is copied from its run's primary task.
        """
        for run_id, primary_task_id in run_primary_pairs:
            primary_task = self.task_store.get(primary_task_id)
            if primary_task is None:
                continue
            finished_at = primary_task.finished_at
            for task in self.task_store.values():
                if task.run_id == run_id and task.status.status != Status.FINISHED:
                    task.finished_at = finished_at
                    task.status.status = Status.FINISHED
                    task.status.sub_status = sub_status
                    task.status.details = details
                    if record := self.task_token_store.pop(task.task_id, None):
                        self.task_token_to_task_id.pop(record.token, None)
                    self._store_task_lifecycle_event(EventType.TASK_UPDATED, task)

    def finish_task(self, task_id: int, sub_status: str, details: str) -> bool:
        """Move an unfinished task to finished."""
        result = super().finish_task(task_id, sub_status, details)
        if result and self._is_primary_task(task_id):
            with self.lock_task_store:
                task = self.task_store.get(task_id)
                if task is not None:
                    # Stop all tasks of the run when the run is stopped
                    if sub_status == SubStatus.STOPPED:
                        finish_sub_status = SubStatus.STOPPED
                        finish_details = "Task stopped because the run was stopped"
                    # Otherwise, fail all tasks of the run
                    else:
                        finish_sub_status = SubStatus.FAILED
                        finish_details = "Task failed because the run finished"
                    self._finish_run_tasks(
                        [(task.run_id, task_id)],
                        sub_status=finish_sub_status,
                        details=finish_details,
                    )
            if self.run_ids[self.task_store[task_id].run_id].space_id is None:
                self.federation_manager.report_run_usage()
        return result

    def _on_task_tokens_expired(self, tasks: list[Task]) -> None:
        """Fail unfinished tasks for runs whose primary task expired and report usage.

        When an expired task is the primary task of a run, this hook marks all
        unfinished tasks in that run as finished with FAILED status, removes any
        associated task tokens, and reports run usage.
        """
        pairs = [
            (task.run_id, task.task_id)
            for task in tasks
            if self._is_primary_task(task.task_id)
        ]
        if not pairs:
            return

        self._finish_run_tasks(
            pairs,
            sub_status=SubStatus.FAILED,
            details="Task failed because the run expired",
        )
        if any(self.run_ids[run_id].space_id is None for run_id, _ in pairs):
            self.federation_manager.report_run_usage()

    def acknowledge_node_heartbeat(
        self, node_id: int, heartbeat_interval: float
    ) -> bool:
        """Acknowledge a heartbeat received from a node, serving as a heartbeat.

        A node is considered online as long as it sends heartbeats within
        the tolerated interval: HEARTBEAT_PATIENCE × heartbeat_interval.
        HEARTBEAT_PATIENCE = N allows for N-1 missed heartbeat before
        the node is marked as offline.
        """
        with self.lock:
            if (
                node := self.nodes.get(node_id)
            ) and node.status != NodeStatus.UNREGISTERED:
                current_dt = now()

                # Set timestamp if the status changes
                if node.status != NodeStatus.ONLINE:  # offline or registered
                    node.status = NodeStatus.ONLINE
                    node.last_activated_at = current_dt.isoformat()

                # Refresh `online_until` and `heartbeat_interval`
                node.online_until = (
                    current_dt.timestamp() + HEARTBEAT_PATIENCE * heartbeat_interval
                )
                node.heartbeat_interval = heartbeat_interval
                return True
            return False

    def store_traffic(self, run_id: int, *, bytes_sent: int, bytes_recv: int) -> None:
        """Store traffic data for the specified `run_id`."""
        # Validate non-negative values
        if bytes_sent < 0 or bytes_recv < 0:
            raise ValueError(
                f"Negative traffic values for run {run_id}: "
                f"bytes_sent={bytes_sent}, bytes_recv={bytes_recv}"
            )

        if bytes_sent == 0 and bytes_recv == 0:
            raise ValueError(
                f"Both bytes_sent and bytes_recv cannot be zero for run {run_id}"
            )

        with self.lock:
            if run_id not in self.run_ids:
                raise ValueError(f"Run {run_id} not found")
            run_record = self.run_ids[run_id]

        with run_record.lock:
            run = run_record.run
            run.bytes_sent += bytes_sent
            run.bytes_recv += bytes_recv

    def add_clientapp_runtime(self, run_id: int, runtime: float) -> None:
        """Add ClientApp runtime to the cumulative total for the specified `run_id`."""
        with self.lock:
            if run_id not in self.run_ids:
                raise ValueError(f"Run {run_id} not found")
            self.run_ids[run_id].run.clientapp_runtime += runtime
