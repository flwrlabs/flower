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
"""In-memory NodeState implementation."""


from collections.abc import Sequence
from dataclasses import dataclass
from logging import ERROR
from threading import Lock
from typing import Literal
from uuid import UUID

from flwr.app import Message
from flwr.common.constant import Status, SubStatus
from flwr.proto.message_pb2 import ObjectTree  # pylint: disable=E0611
from flwr.proto.task_pb2 import Task  # pylint: disable=E0611
from flwr.supercore import log
from flwr.supercore.constant import MESSAGE_TIME_ENTRY_MAX_AGE_SECONDS, TaskType
from flwr.supercore.corestate.in_memory_corestate import InMemoryCoreState
from flwr.supercore.date import now
from flwr.supercore.object_store import ObjectStore
from flwr.supercore.run import Run
from flwr.supercore.utils import uint64_to_int64

from .nodestate import NodeState


@dataclass
class TimeEntry:
    """Data class to represent a time entry."""

    starting_at: float
    finished_at: float | None = None


class InMemoryNodeState(
    NodeState, InMemoryCoreState
):  # pylint: disable=too-many-instance-attributes
    """In-memory NodeState implementation."""

    def __init__(self, object_store: ObjectStore) -> None:
        super().__init__(object_store)
        # Store node_id
        self.node_id: int | None = None
        # Store run ID to Run mapping
        self.run_store: dict[int, Run] = {}
        self.lock_run_store = Lock()
        # Store msg ID to TimeEntry mapping
        self.time_store: dict[str, TimeEntry] = {}
        self.lock_time_store = Lock()
        # Guard connector ownership with the same lock as the tasks themselves.
        self._connector_parents: dict[int, int] = {}

    def create_task(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        task_type: str,
        run_id: int,
        space_id: str | None,
        fab_hash: str | None = None,
        model_ref: str | None = None,
        connector_ref: str | None = None,
        connector_id: int | None = None,
        requesting_task_id: int | None = None,
    ) -> int | None:
        """Record the ClientApp owner before an executor can claim its connector."""
        with self.lock_task_store:
            task_id = super().create_task(
                task_type=task_type,
                run_id=run_id,
                space_id=space_id,
                fab_hash=fab_hash,
                model_ref=model_ref,
                connector_ref=connector_ref,
                connector_id=connector_id,
                requesting_task_id=requesting_task_id,
            )
            if (
                task_id is not None
                and task_type == TaskType.CONNECTOR
                and requesting_task_id is not None
                and self.task_store[requesting_task_id].type == TaskType.CLIENT_APP
            ):
                self._connector_parents[task_id] = requesting_task_id
            return task_id

    def store_task_message(self, message: Message) -> bool:
        """Only the owning ClientApp may send requests to its connector."""
        with self.lock_task_store:
            dst_task_id = message.metadata.dst_task_id
            if dst_task_id is not None:
                owner = self._connector_parents.get(dst_task_id)
                if owner is not None and owner != message.metadata.src_task_id:
                    return False
            return super().store_task_message(message)

    def get_connector_parent(self, task_id: int) -> Task | None:
        """Read the live parent and child together, including heartbeat expiry."""
        with self.lock_task_store:
            self._cleanup_expired_task_tokens_locked()
            parent_id = self._connector_parents.get(task_id)
            if parent_id is None:
                return None
            parent = self.task_store[parent_id]
            child = self.task_store[task_id]
            if (
                parent.status.status != Status.RUNNING
                or child.status.status != Status.RUNNING
                or parent.run_id != child.run_id
            ):
                return None
            result = Task()
            result.CopyFrom(parent)
            return result

    def finish_task(self, task_id: int, sub_status: str, details: str) -> bool:
        """Stop dependent connectors before releasing the task lock."""
        with self.lock_task_store:
            if not super().finish_task(task_id, sub_status, details):
                return False
            self._cleanup_connectors(task_id)
            return True

    def _on_task_tokens_expired(self, tasks: list[Task]) -> None:
        """Clean up terminal tasks while preserving ownership across launch retries."""
        for task in tasks:
            self._cleanup_connectors(task.task_id)

    def _cleanup_connectors(self, task_id: int) -> None:
        # A connector can finish independently while its ClientApp keeps running.
        if self._connector_parents.pop(task_id, None) is not None:
            return

        # Pending children have no heartbeat to expire. Running children may
        # still be polling for a request that the ClientApp never sent.
        for child, owner in list(self._connector_parents.items()):
            if owner == task_id:
                super().finish_task(child, SubStatus.STOPPED, "ClientApp finished.")
                self._connector_parents.pop(child, None)

    def set_node_id(self, node_id: int | None) -> None:
        """Set the node ID."""
        self.node_id = node_id

    def get_node_id(self) -> int:
        """Get the node ID."""
        if self.node_id is None:
            raise ValueError("Node ID not set")
        return self.node_id

    def store_message_and_object_tree(
        self, message: Message, object_tree: ObjectTree, session_id: str
    ) -> tuple[bool, list[str]]:
        """Store a Message and preregister its ObjectTree."""
        # Always acquire the push-session lock before the message-store lock
        with self._lock_object_push_sessions, self.lock_message_store:
            if not self.store_messages([message])[0]:
                return False, []

            if self.message_store[message.metadata.message_id].message is None:
                return True, []

            missing_objects = self.preregister_object_tree(object_tree, session_id)
            return True, missing_objects

    def store_run(self, run: Run) -> None:
        """Store a run."""
        with self.lock_run_store:
            self.run_store[run.run_id] = run

    def get_run(  # pylint: disable=too-many-arguments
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
        """Retrieve locally stored runs matching the specified filters."""
        with self.lock_run_store:
            if run_ids is None:
                runs = list(self.run_store.values())
            else:
                runs = [
                    self.run_store[run_id]
                    for run_id in set(run_ids)
                    if run_id in self.run_store
                ]
            if space_ids is not None:
                runs = [run for run in runs if run.space_id in space_ids]
            if agent_ids is not None:
                runs = [run for run in runs if run.agent_id in agent_ids]
            if statuses is not None:
                runs = [run for run in runs if run.status.status in statuses]
            if flwr_aids is not None:
                runs = [run for run in runs if run.flwr_aid in flwr_aids]
            if federation_ids is not None:
                runs = [
                    run
                    for run in runs
                    if run.federation_id in federation_ids
                    or (None in federation_ids and run.space_id is not None)
                ]
            if order_by is not None:
                runs.sort(
                    key=lambda run: (run.pending_at, uint64_to_int64(run.run_id)),
                    reverse=not ascending,
                )
            return runs[skip : skip + limit if limit is not None else None]

    def _get_run_ids_for_space(self, space_id: str) -> Sequence[int]:
        """Return IDs of locally stored runs in the given Space."""
        with self.lock_run_store:
            return [
                run_id
                for run_id, run in self.run_store.items()
                if run.space_id == space_id
            ]

    def record_message_processing_start(self, message_id: str) -> None:
        """Record the start time of message processing based on the message ID."""
        with self.lock_time_store:
            self.time_store[message_id] = TimeEntry(starting_at=now().timestamp())

    def record_message_processing_end(self, message_id: str) -> None:
        """Record the end time of message processing based on the message ID."""
        with self.lock_time_store:
            if message_id not in self.time_store:
                log(
                    ERROR,
                    "Cannot record end time: Message ID %s not found.",
                    message_id,
                )
                return
            entry = self.time_store[message_id]
            entry.finished_at = now().timestamp()

    def get_message_processing_duration(self, message_id: str) -> float:
        """Get the message processing duration based on the message ID."""
        # Cleanup old message processing times
        self._cleanup_old_message_times()
        with self.lock_time_store:
            if message_id not in self.time_store:
                log(
                    ERROR,
                    "Cannot get processing duration: Message ID %s not found.",
                    message_id,
                )
                return 0.0

            entry = self.time_store[message_id]
            if entry.starting_at is None or entry.finished_at is None:
                log(
                    ERROR,
                    "Start time or end time for message ID %s is missing.",
                    message_id,
                )
                return 0.0

            duration = entry.finished_at - entry.starting_at
            return duration

    def _cleanup_old_message_times(self) -> None:
        """Remove time entries older than MESSAGE_TIME_ENTRY_MAX_AGE_SECONDS."""
        with self.lock_time_store:
            cutoff = now().timestamp() - MESSAGE_TIME_ENTRY_MAX_AGE_SECONDS
            to_delete = [
                msg_id
                for msg_id, entry in self.time_store.items()
                if entry.finished_at and entry.finished_at < cutoff
            ]

            # Delete the identified entries
            for msg_id in to_delete:
                del self.time_store[msg_id]
