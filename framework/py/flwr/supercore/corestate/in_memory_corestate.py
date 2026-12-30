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
"""In-memory CoreState implementation."""

# pylint: disable=too-many-lines
import hashlib
import secrets
from bisect import bisect_right
from collections.abc import Callable, Collection, Iterator, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from logging import ERROR
from operator import attrgetter
from threading import Lock, RLock
from typing import Literal, cast
from uuid import UUID, uuid4

from google.protobuf.json_format import MessageToDict

from flwr.app import Context, Message
from flwr.app.metadata import Metadata
from flwr.common.constant import (
    FLWR_TASK_TOKEN_LENGTH,
    HEARTBEAT_DEFAULT_INTERVAL,
    HEARTBEAT_PATIENCE,
    SERIES_ID_NUM_BYTES,
    TASK_ID_NUM_BYTES,
    Status,
    SubStatus,
)
from flwr.common.serde import run_to_proto
from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    Agent,
    AgentConfig,
    AppInfo,
    Automation,
    BootstrapResponse,
    Event,
    GetNotificationPreferencesResponse,
    Notification,
    NotificationPreferences,
    StartRunRequest,
    StreamEventsResponse,
)
from flwr.proto.file_pb2 import File, FileMetadata  # pylint: disable=E0611
from flwr.proto.message_pb2 import ObjectTree  # pylint: disable=E0611
from flwr.proto.run_pb2 import Run as ProtoRun  # pylint: disable=E0611
from flwr.proto.runseries_pb2 import (  # pylint: disable=E0611
    CompactedContext,
    RunSeries,
)
from flwr.proto.space_pb2 import (  # pylint: disable=E0611
    Space,
    SpaceItem,
    SpaceParticipant,
)
from flwr.proto.task_pb2 import (  # pylint: disable=E0611
    Task,
    TaskEvent,
    TaskStatus,
    TaskUsage,
)
from flwr.supercore import log
from flwr.supercore.constant import (
    FLOWER_AGENT_APP_ID,
    OBJECT_PUSH_SESSION_TTL_SECONDS,
    AutomationStatus,
    ConnectorToolGrantMode,
    EventType,
    SpaceItemType,
    TaskType,
)
from flwr.supercore.date import now
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.fab import Fab
from flwr.supercore.notifier import NoOpNotifier
from flwr.supercore.typing import ConnectorOAuthSessionRecord, ConnectorRecord

from ..object_store import ObjectStore
from .corestate import CoreState, _validate_space_item
from .utils import (
    generate_rand_int_from_bytes,
    validate_event_cursor,
    validate_message_metadata,
    validate_space_id,
    validate_task_event_data,
    validate_task_message,
)

FileKey = tuple[str, str]
FileRevisionKey = tuple[str, str, int]


@dataclass
class TokenRecord:
    """Record containing token and heartbeat information."""

    token: str
    active_until: datetime


@dataclass
class TaskUsageRecord:
    """Record containing task usage and reporting metadata."""

    id: int
    task_id: int
    run_id: int
    usage: TaskUsage
    created_at: datetime
    reported_at: datetime | None


@dataclass
class AutomationRecord:
    """Record containing automation metadata and run template."""

    automation: Automation
    start_run_request: StartRunRequest


@dataclass(frozen=True)
class FederationAppRecord:  # pylint: disable=too-many-instance-attributes
    """Record containing a federation app and its association metadata."""

    federation_id: str
    app_id: str
    fab_hash: str
    app_type: str
    is_hub_app: bool
    display_name: str | None
    description: str | None
    color: str | None
    added_by: str
    added_at: datetime
    updated_at: datetime


@dataclass
class ObjectPushSession:
    """In-memory object push session."""

    run_id: int
    expires_at: datetime
    root_object_ids: set[str]
    pending_object_ids: set[str]


@dataclass
class MessageRecord:
    """Retain metadata after releasing the pending Message reference."""

    metadata: Metadata
    message: Message | None


@dataclass
class FileRecord:
    """Retain the file head when its contents are deleted."""

    latest_revision: int
    is_deleted: bool
    size_bytes: int


@dataclass(frozen=True)
class FileRevisionRecord:
    """Retain immutable file contents and their creation time."""

    data: bytes
    created_at: datetime


class InMemoryCoreState(
    CoreState
):  # pylint: disable=R0904,too-many-instance-attributes
    """In-memory CoreState implementation."""

    # pylint: disable-next=too-many-statements
    def __init__(self, object_store: ObjectStore) -> None:
        self._object_store = object_store
        self.file_store: dict[FileKey, FileRecord] = {}
        self.file_revision_store: dict[FileRevisionKey, FileRevisionRecord] = {}
        self.lock_file_store = Lock()
        self.message_store: dict[str, MessageRecord] = {}
        self.pending_message_ids_by_dst: dict[int, set[str]] = {}
        self.lock_message_store = RLock()
        self.agent_store: dict[str, dict[UUID, Agent]] = {}
        self.agent_config_store: dict[tuple[UUID, int], AgentConfig] = {}
        self.deleted_agent_store: dict[UUID, datetime] = {}
        self.lock_agent_store = RLock()
        self.event_store: dict[UUID, Event] = {}
        self.user_event_store: dict[str, list[UUID]] = {}
        self.fab_store: dict[str, Fab] = {}
        self.lock_fab_store = Lock()
        self.federation_app_store: dict[tuple[str, str], FederationAppRecord] = {}
        self.lock_federation_app_store = Lock()
        self.connector_store: dict[int, ConnectorRecord] = {}
        # Share the connector lock so writes and connection deletion stay atomic.
        self.connector_tool_permission_store: dict[int, dict[str, str]] = {}
        self.connector_id_counter = 0
        self.lock_connector_store = Lock()
        self.run_connector_store: dict[int, set[int]] = {}
        self.lock_run_connector_store = Lock()
        self.connector_oauth_session_store: dict[str, ConnectorOAuthSessionRecord] = {}
        self.lock_connector_oauth_session_store = Lock()
        self.nonce_store: dict[tuple[str, str], float] = {}
        self.lock_nonce_store = Lock()
        self.run_series_store: dict[int, RunSeries] = {}
        self.agent_run_series_ids: set[int] = set()
        self.lock_run_series_store = Lock()
        self.space_store: dict[str, Space] = {}
        self.space_item_store: dict[str, list[SpaceItem]] = {}
        self.space_item_id_counter = 0
        self.lock_space_store = RLock()
        self.space_participant_item_cursors: dict[tuple[str, str | UUID], int] = {}
        self.run_series_context_store: dict[int, Context] = {}
        self.lock_run_series_context_store = Lock()
        self.compacted_context_store: dict[int, CompactedContext] = {}
        self.lock_compacted_context_store = Lock()
        self._next_compacted_context_id = 1
        self.automation_store: dict[int, AutomationRecord] = {}
        self.lock_automation_store = RLock()
        self._next_automation_id = 1
        self.task_store: dict[int, Task] = {}
        # Store task ID to token mapping
        self.task_token_store: dict[int, TokenRecord] = {}
        # Store token to task ID mapping
        self.task_token_to_task_id: dict[str, int] = {}
        self.task_logs: dict[int, list[tuple[float, str]]] = {}
        self.log_lock = Lock()
        self.task_usage_store: dict[int, TaskUsageRecord] = {}
        self.lock_task_usage_store = Lock()
        self._next_task_usage_id = 1
        self.lock_task_store = RLock()
        self.task_message_store: dict[str, Message] = {}
        self.lock_task_message_store = Lock()
        self.task_event_store: dict[int, list[TaskEvent]] = {}
        self.lock_task_event_store = Lock()
        self._next_task_event_id = 1
        self._object_push_sessions: dict[str, ObjectPushSession] = {}
        # Store root object ID to session ID mapping
        self._object_push_session_by_root: dict[str, str] = {}
        self._lock_object_push_sessions = RLock()
        self._notifier = NoOpNotifier()

    @property
    def object_store(self) -> ObjectStore:
        """Return the ObjectStore instance used by this CoreState."""
        return self._object_store

    def store_messages(self, messages: Sequence[Message]) -> list[bool]:
        """Store one or more Messages."""
        results = []
        with self.lock_message_store:
            for message in messages:
                # Validate metadata before handling duplicate Message IDs.
                metadata = message.metadata
                errors = validate_message_metadata(metadata)
                if errors:
                    log(ERROR, errors)
                    results.append(False)
                    continue

                # Accept duplicates without changing their delivery state.
                if metadata.message_id in self.message_store:
                    results.append(True)
                    continue

                # Reject correlation references to unknown Messages.
                if metadata.reply_to_message_id and (
                    metadata.reply_to_message_id not in self.message_store
                ):
                    results.append(False)
                    continue

                # Share Messages for flwr-simulation; snapshot retained metadata.
                self.message_store[metadata.message_id] = MessageRecord(
                    metadata=deepcopy(metadata), message=message
                )

                # Index pending delivery under the Message's destination.
                self.pending_message_ids_by_dst.setdefault(
                    metadata.dst_node_id, set()
                ).add(metadata.message_id)
                results.append(True)
        return results

    def get_messages(
        self,
        *,
        dst_node_id: int,
        run_id: int | None = None,
        reply_to_message_ids: Collection[str] | None = None,
        limit: int | None = None,
    ) -> list[Message]:
        """Get pending Messages for the provided destination node ID."""
        # Reject invalid limits.
        if limit is not None and limit <= 0:
            raise ValueError("`limit` must be greater than zero")

        current = now().timestamp()
        messages = []
        with self.lock_message_store:
            # Snapshot this inbox's pending IDs so expiration can remove entries.
            pending_ids = self.pending_message_ids_by_dst.get(dst_node_id, set())
            for message_id in pending_ids.copy():
                # Narrow the destination inbox to the optional run.
                record = self.message_store[message_id]
                message = cast(Message, record.message)  # Only pending are indexed
                metadata = record.metadata
                if run_id is not None and metadata.run_id != run_id:
                    continue

                # Release our reference without mutating Messages used by simulation.
                if metadata.created_at + metadata.ttl <= current:
                    self._clear_message_locked(message_id)
                    continue

                # Apply reply-to filtering.
                if reply_to_message_ids is not None:
                    if metadata.reply_to_message_id not in reply_to_message_ids:
                        continue

                messages.append(message)

        # Apply a stable order before limiting the live results.
        messages.sort(
            key=lambda msg: (msg.metadata.created_at, msg.metadata.message_id)
        )
        return messages[:limit]

    def acknowledge_messages(self, message_ids: Collection[str]) -> None:
        """Acknowledge Messages based on the provided Message IDs."""
        # Release each pending delivery without mutating Messages held by callers.
        with self.lock_message_store:
            for message_id in message_ids:
                self._clear_message_locked(message_id)

    def cancel_messages(
        self,
        *,
        message_ids: Collection[str] | None = None,
        run_id: int | None = None,
    ) -> None:
        """Cancel pending Messages based on the specified filters."""
        # Require an explicit scope to prevent accidental cancellation of all inboxes.
        if message_ids is None and run_id is None:
            raise ValueError("Either `message_ids` or `run_id` must be supplied")

        with self.lock_message_store:
            if message_ids is not None:
                candidates = message_ids
            else:
                # Snapshot pending IDs when cancelling across destination inboxes.
                candidates = [
                    message_id
                    for pending_ids in self.pending_message_ids_by_dst.values()
                    for message_id in pending_ids
                ]

            # Intersect the ID and run filters before releasing matching Messages.
            for message_id in candidates:
                record = self.message_store.get(message_id)
                if record is not None and (
                    run_id is None or record.metadata.run_id == run_id
                ):
                    self._clear_message_locked(message_id)

    def _clear_message_locked(self, message_id: str) -> None:
        """End pending delivery while holding the message-store lock."""
        # Unknown and already cleared Messages have no further side effects.
        record = self.message_store.get(message_id)
        if record is None or record.message is None:
            return

        # Retain metadata without mutating the Message used by simulation.
        self.object_store.delete(message_id)
        record.message = None

        # Remove the delivery from its destination index and drop empty inboxes.
        dst_node_id = record.metadata.dst_node_id
        pending_ids = self.pending_message_ids_by_dst[dst_node_id]
        pending_ids.remove(message_id)
        if not pending_ids:
            del self.pending_message_ids_by_dst[dst_node_id]

    def start_session(self, run_id: int) -> str:
        """Start a run-scoped object push session."""
        session_id = str(uuid4())
        with self._lock_object_push_sessions:
            self._object_push_sessions[session_id] = ObjectPushSession(
                run_id=run_id,
                expires_at=now() + timedelta(seconds=OBJECT_PUSH_SESSION_TTL_SECONDS),
                root_object_ids=set(),
                pending_object_ids=set(),
            )
        return session_id

    def delete_sessions_in_run(self, run_id: int) -> None:
        """Delete all object push session bookkeeping for a run."""
        with self._lock_object_push_sessions:
            session_ids = [
                session_id
                for session_id, session in self._object_push_sessions.items()
                if session.run_id == run_id
            ]
            for session_id in session_ids:
                self._cleanup_push_session(session_id, cleanup_messages=False)

    def preregister_object_tree(
        self, object_tree: ObjectTree, session_id: str
    ) -> list[str]:
        """Preregister an object tree and record its missing objects."""
        with self._lock_object_push_sessions:
            session = self._object_push_sessions.get(session_id)
            if session is None:
                raise ValueError(f"Unknown object push session: {session_id}")

            # Preregister the tree and collect its currently missing objects
            missing_objects = self.object_store.preregister(session.run_id, object_tree)

            # Remove bookkeeping for an older session owning the same root
            old_session_id = self._object_push_session_by_root.get(
                object_tree.object_id
            )
            if old_session_id is not None and old_session_id != session_id:
                self._cleanup_push_session(old_session_id, cleanup_messages=False)

            # Record root ownership and pending objects for the session
            session.root_object_ids.add(object_tree.object_id)
            session.pending_object_ids.update(missing_objects)
            self._object_push_session_by_root[object_tree.object_id] = session_id
            return missing_objects

    def store_object(
        self,
        run_id: int,
        session_id: str,
        object_id: str,
        object_content: bytes,
    ) -> bool:
        """Store an object if it is pending for an active push session."""
        with self._lock_object_push_sessions:
            # Support legacy SuperNodes that do not send a session ID
            if not session_id:
                sessions = self._object_push_sessions.items()
                session_id = next(
                    (
                        candidate_id
                        for candidate_id, candidate in sessions
                        if object_id in candidate.pending_object_ids
                    ),
                    "",
                )
                if not session_id:
                    return False

            # Validate session ownership and pending-object membership
            session = self._object_push_sessions.get(session_id)
            if (
                session is None
                or session.run_id != run_id
                or object_id not in session.pending_object_ids
            ):
                return False

            # Reject expired sessions and clean up their messages and objects
            if session.expires_at <= now():
                self._cleanup_push_session(session_id, cleanup_messages=True)
                return False

            # Store the object, mark it complete, and refresh the session TTL
            try:
                self.object_store.put(object_id, object_content)
            except Exception as err:  # pylint: disable=broad-exception-caught
                log(ERROR, "Failed to store object %s: %s", object_id, err)
                return False
            session.pending_object_ids.remove(object_id)
            session.expires_at = now() + timedelta(
                seconds=OBJECT_PUSH_SESSION_TTL_SECONDS
            )

            # Remove session bookkeeping once every pending object is stored
            if not session.pending_object_ids:
                self._cleanup_push_session(session_id, cleanup_messages=False)
            return True

    def get_object(self, run_id: int, object_id: str) -> bytes | None:
        """Get an object and clean up expired push sessions when needed."""
        with self._lock_object_push_sessions:
            # Return immediately unless the object is known but unavailable
            content = self.object_store.get(object_id)
            if content != b"":
                return content

            # Find expired sessions in this run that are waiting for the object
            current = now()
            expired_session_ids = [
                session_id
                for session_id, session in self._object_push_sessions.items()
                if session.run_id == run_id
                and object_id in session.pending_object_ids
                and session.expires_at <= current
            ]
            if not expired_session_ids:
                return content

            # Clean up every expired session, then return the resulting object state
            for session_id in expired_session_ids:
                self._cleanup_push_session(session_id, cleanup_messages=True)
            return self.object_store.get(object_id)

    def _cleanup_push_session(self, session_id: str, *, cleanup_messages: bool) -> None:
        """Remove an object push session and optionally its messages."""
        with self._lock_object_push_sessions:
            session = self._object_push_sessions.pop(session_id, None)
            if session is None:
                return

            # Remove root ownership entries still belonging to this session
            for object_id in session.root_object_ids:
                if self._object_push_session_by_root.get(object_id) == session_id:
                    del self._object_push_session_by_root[object_id]

        # Delete expired object trees and cancel their pending messages
        if cleanup_messages and session.root_object_ids:
            for object_id in session.root_object_ids:
                self.object_store.delete(object_id)
            self.cancel_messages(message_ids=session.root_object_ids)

    def put_file(
        self, scope: str, key: str, data: bytes, expected_revision: int | None
    ) -> int:
        """Create or update a file with a revision precondition."""
        with self.lock_file_store:
            head = self.file_store.get((scope, key))
            live_revision = (
                head.latest_revision
                if head is not None and not head.is_deleted
                else None
            )
            if live_revision != expected_revision:
                raise FlowerError(
                    ApiErrorCode.RUNTIME_FILE_REVISION_CONFLICT,
                    "File revision precondition failed.",
                )
            revision = head.latest_revision + 1 if head is not None else 1
            self.file_revision_store[scope, key, revision] = FileRevisionRecord(
                data=data, created_at=now()
            )
            self.file_store[scope, key] = FileRecord(revision, False, len(data))
            return revision

    def get_file(self, scope: str, key: str) -> File | None:
        """Return the current file, or None if absent or deleted."""
        with self.lock_file_store:
            head = self.file_store.get((scope, key))
            if head is None or head.is_deleted:
                return None
            return File(
                metadata=FileMetadata(
                    key=key, revision=head.latest_revision, size_bytes=head.size_bytes
                ),
                data=self.file_revision_store[scope, key, head.latest_revision].data,
            )

    def list_files(
        self, scope: str, prefix: str, start_after: str, limit: int | None
    ) -> Sequence[FileMetadata]:
        """List live file metadata in lexicographic key order."""
        with self.lock_file_store:
            return [
                FileMetadata(
                    key=key, revision=head.latest_revision, size_bytes=head.size_bytes
                )
                for (file_scope, key), head in sorted(self.file_store.items())
                if file_scope == scope
                and not head.is_deleted
                and key.startswith(prefix)
                and (not start_after or key > start_after)
            ][:limit]

    def delete_file(self, scope: str, key: str, expected_revision: int) -> None:
        """Delete a file with a matching revision, preserving revision history."""
        with self.lock_file_store:
            head = self.file_store.get((scope, key))
            if (
                head is None
                or head.is_deleted
                or head.latest_revision != expected_revision
            ):
                raise FlowerError(
                    ApiErrorCode.RUNTIME_FILE_REVISION_CONFLICT,
                    "File revision precondition failed.",
                )
            head.is_deleted = True

    def create_agent(
        self,
        flwr_aid: str,
        handle: str,
        config: AgentConfig,
    ) -> Agent | None:
        """Create an agent and its initial Space together."""
        if not flwr_aid or not handle or not config.name or not config.app_spec:
            return None
        if (config.HasField("title") and not config.title) or (
            config.HasField("description") and not config.description
        ):
            return None
        with self.lock_space_store, self.lock_agent_store:
            created_at = now().isoformat()
            agent_id = uuid4()
            space_id = f"@{handle}/{agent_id}"
            validate_space_id(space_id)
            if space_id in self.space_store:
                raise ValueError("Space ID already exists")
            feed = self.user_event_store.setdefault(flwr_aid, [])
            feed_start = len(feed)
            try:
                # Create the Space first so the agent can record it as its default.
                space = Space(id=space_id, created_at=created_at)
                self.space_store[space_id] = space
                self.space_item_store[space_id] = []
                agent = Agent(
                    id=str(agent_id),
                    config=config,
                    created_at=created_at,
                    updated_at=created_at,
                    default_space_id=space_id,
                    config_version=1,
                )
                self.agent_store.setdefault(flwr_aid, {})[agent_id] = agent
                self.agent_config_store[(agent_id, 1)] = agent.config
                space.participants.extend(
                    [
                        SpaceParticipant(flwr_aid=flwr_aid),
                        SpaceParticipant(agent_id=str(agent_id)),
                    ]
                )
                # Emit events after membership is complete, preserving their order.
                self.store_event(EventType.AGENT_CREATED, agent, [flwr_aid])
                self.store_event(
                    EventType.SPACE_CREATED, space, [flwr_aid], space_id=space_id
                )
            except Exception:
                for event_id in feed[feed_start:]:
                    del self.event_store[event_id]
                del feed[feed_start:]
                self.agent_store.get(flwr_aid, {}).pop(agent_id, None)
                self.agent_config_store.pop((agent_id, 1), None)
                self.space_store.pop(space_id, None)
                self.space_item_store.pop(space_id, None)
                raise
            return agent

    def update_agent(
        self,
        flwr_aid: str,
        agent_id: UUID,
        expected_config_version: int,
        config: AgentConfig,
    ) -> Agent | None:
        """Publish a configuration snapshot and event under the state locks."""
        if not config.name.strip():
            raise ValueError("Agent name must be nonempty.")
        with self.lock_space_store, self.lock_agent_store:
            current = self.agent_store.get(flwr_aid, {}).get(agent_id)
            if current is None or agent_id in self.deleted_agent_store:
                return None
            if current.config.app_spec != config.app_spec:
                raise ValueError("AgentApp specification cannot be changed.")
            if current.config_version != expected_config_version:
                raise FlowerError(
                    ApiErrorCode.AGENT_CONFIG_VERSION_CONFLICT,
                    "Agent configuration version precondition failed.",
                )
            agent = Agent(
                id=current.id,
                config=config,
                config_version=current.config_version + 1,
                default_space_id=current.default_space_id,
                created_at=current.created_at,
                updated_at=now().isoformat(),
            )
            if not config.title:
                agent.config.ClearField("title")
            if not config.description:
                agent.config.ClearField("description")
            self.store_event(EventType.AGENT_UPDATED, agent, [flwr_aid])
            self.agent_config_store[(agent_id, agent.config_version)] = agent.config
            self.agent_store[flwr_aid][agent_id] = agent
            return agent

    def delete_agent(self, flwr_aid: str, agent_id: UUID) -> bool:
        """Archive an agent and clean up its activity and connectors under locks."""
        with (
            self.lock_task_store,
            self.lock_automation_store,
            self.lock_space_store,
            self.lock_agent_store,
        ):
            current = self.agent_store.get(flwr_aid, {}).get(agent_id)
            if current is None:
                return False
            if agent_id in self.deleted_agent_store:
                return True
            deleted_at = now()
            agent = Agent()
            agent.CopyFrom(current)
            agent.updated_at = deleted_at.isoformat()
            # Remove active and terminal schedules before the Agent's deletion event.
            for record in self.automation_store.values():
                automation = record.automation
                if automation.agent_id != str(agent_id):
                    continue
                if automation.status == AutomationStatus.ACTIVE:
                    automation.status = AutomationStatus.STOPPED
                    automation.updated_at = deleted_at.isoformat()
                    automation.stopped_at = deleted_at.isoformat()
                self._store_automation_lifecycle_event(
                    EventType.AUTOMATION_DELETED, automation
                )
            self.store_event(EventType.AGENT_DELETED, agent, [flwr_aid])
            self.deleted_agent_store[agent_id] = deleted_at
            self.agent_store[flwr_aid][agent_id] = agent
            for run in self.get_run(
                agent_ids=[agent_id],
                statuses=[Status.PENDING, Status.STARTING, Status.RUNNING],
            ):
                self.finish_task(
                    cast(int, run.primary_task_id),
                    SubStatus.STOPPED,
                    "Agent was deleted",
                )
            for connector in self.get_agent_connectors(agent_id):
                self.delete_connector(None, connector.connector_id, agent_id=agent_id)
            return True

    def get_agent(self, flwr_aid: str, agent_id: UUID) -> Agent | None:
        """Return an owned active agent, or None if unavailable."""
        with self.lock_agent_store:
            if agent_id in self.deleted_agent_store:
                return None
            return self.agent_store.get(flwr_aid, {}).get(agent_id)

    def get_default_space(self, flwr_aid: str, agent_id: UUID) -> str | None:
        """Return the default Space ID of an owned active agent."""
        with self.lock_agent_store:
            agent = self.agent_store.get(flwr_aid, {}).get(agent_id)
            if (
                agent is None
                or not agent.default_space_id
                or agent_id in self.deleted_agent_store
            ):
                return None
            return agent.default_space_id

    def list_agents(self, flwr_aid: str) -> Sequence[Agent]:
        """List an account's agents in creation order."""
        if not flwr_aid:
            return []
        with self.lock_agent_store:
            # Preserve creation order across configuration updates and soft deletion.
            return [
                agent
                for agent_id, agent in self.agent_store.get(flwr_aid, {}).items()
                if agent_id not in self.deleted_agent_store
            ]

    def get_bootstrap(self, flwr_aid: str) -> BootstrapResponse:
        """Read the feed cursor before fetching visible state."""
        with self.lock_space_store:
            head = len(self.user_event_store.get(flwr_aid, []))
        agents = self.list_agents(flwr_aid)
        spaces = self.get_spaces(flwr_aid)
        return BootstrapResponse(
            agents=agents,
            spaces=spaces,
            # Creation order keeps status changes from moving schedules in the UI.
            automations=self.list_automations(
                agent_ids=[UUID(agent.id) for agent in agents], order_by="created_at"
            ),
            # Match the Run creation events delivered to Space participants.
            active_runs=[
                run_to_proto(run)
                for run in self.get_run(
                    space_ids=[space.id for space in spaces],
                    statuses=[Status.PENDING, Status.STARTING, Status.RUNNING],
                )
            ],
            # Capture recipient notifications after the cursor so changes can replay.
            notifications=self._notifier.list_notifications(flwr_aid),
            cursor=head,
        )

    def set_notification_state(
        self,
        flwr_aid: str,
        notification_id: UUID,
        *,
        read: bool | None = None,
        archived: bool | None = None,
    ) -> Notification:
        """Delegate recipient-scoped read and archive updates to the notifier."""
        return self._notifier.set_notification_state(
            flwr_aid, notification_id, read=read, archived=archived
        )

    def get_notification_preferences(
        self, flwr_aid: str
    ) -> GetNotificationPreferencesResponse:
        """Delegate recipient-scoped settings to the configured notifier."""
        return self._notifier.get_notification_preferences(flwr_aid)

    def set_notification_preferences(
        self, flwr_aid: str, preferences: Sequence[NotificationPreferences]
    ) -> None:
        """Delegate the recipient's explicit channel choices to the notifier."""
        self._notifier.set_notification_preferences(flwr_aid, preferences)

    def store_event(
        self,
        event_type: str,
        payload: (
            Agent | Automation | Space | SpaceItem | ProtoRun | Task | Notification
        ),
        recipients: Sequence[str] | None = None,
        space_id: str | None = None,
    ) -> UUID:
        """Create an event and its deliveries, returning its UUID."""
        event_id = uuid4()
        event = Event(
            event_id=str(event_id), type=event_type, created_at=now().isoformat()
        )
        event.payload.update(MessageToDict(payload, preserving_proto_field_name=True))
        event.payload.SetInParent()
        if space_id is not None:
            event.space_id = space_id
        with self.lock_space_store:
            if space_id is not None and space_id not in self.space_store:
                raise ValueError("Event Space does not exist")
            if recipients is None:
                if space_id is None:
                    raise ValueError("Provide recipients or a space_id")
                recipients = [
                    p.flwr_aid
                    for p in self.space_store[space_id].participants
                    if p.flwr_aid
                ]
            self.event_store[event_id] = event
            for user_id in sorted(set(recipients)):
                self.user_event_store.setdefault(user_id, []).append(event_id)
        return event_id

    def get_user_events(
        self, flwr_aid: str, after_seq: int = 0, *, limit: int = 100
    ) -> Sequence[StreamEventsResponse]:
        """Return a non-consuming page, filtering current Space access."""
        with self.lock_space_store:
            feed = self.user_event_store.get(flwr_aid, [])
            head = len(feed)
            validate_event_cursor(after_seq, head, limit)
            viewer = SpaceParticipant(flwr_aid=flwr_aid)
            results = []
            for seq in range(after_seq + 1, head + 1):
                event = self.event_store[feed[seq - 1]]
                if event.HasField("space_id"):
                    space = self.space_store.get(event.space_id)
                    if space is None or viewer not in space.participants:
                        continue
                results.append(StreamEventsResponse(seq=seq, event=event))
                if len(results) == limit:
                    break
            if not results and head > after_seq:
                results.append(StreamEventsResponse(seq=head))
            return results

    def store_fab(self, fab: Fab) -> str:
        """Store a FAB."""
        fab_hash = hashlib.sha256(fab.content).hexdigest()
        if fab.hash_str and fab.hash_str != fab_hash:
            raise ValueError(
                f"FAB hash mismatch: provided {fab.hash_str}, computed {fab_hash}"
            )
        with self.lock_fab_store:
            # Keep launch behavior: last write wins for metadata under the same
            # content hash.
            self.fab_store[fab_hash] = Fab(
                hash_str=fab_hash,
                content=fab.content,
                verifications=dict(fab.verifications),
            )
        return fab_hash

    def store_app(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        fab: Fab,
        federation_id: str,
        app_id: str,
        app_type: str,
        added_by: str,
        is_hub_app: bool = False,
        display_name: str | None = None,
        description: str | None = None,
        color: str | None = None,
    ) -> str:
        """Store a FAB and associate its app with a federation."""
        if not all((federation_id, app_id, app_type, added_by)):
            raise ValueError(
                "Federation ID, app ID, app type, and added by are required"
            )
        fab_hash = hashlib.sha256(fab.content).hexdigest()
        if fab.hash_str and fab.hash_str != fab_hash:
            raise ValueError(
                f"FAB hash mismatch: provided {fab.hash_str}, computed {fab_hash}"
            )
        key = (federation_id, app_id)
        current_time = now()
        with self.lock_fab_store, self.lock_federation_app_store:
            # Keep launch behavior: last write wins for metadata under the same
            # content hash.
            self.fab_store[fab_hash] = Fab(
                hash_str=fab_hash,
                content=fab.content,
                verifications=dict(fab.verifications),
            )
            existing = self.federation_app_store.get(key)
            self.federation_app_store[key] = FederationAppRecord(
                federation_id=federation_id,
                app_id=app_id,
                fab_hash=fab_hash,
                app_type=app_type,
                is_hub_app=is_hub_app,
                display_name=display_name,
                description=description,
                color=color,
                added_by=existing.added_by if existing else added_by,
                added_at=existing.added_at if existing else current_time,
                updated_at=current_time,
            )
        return fab_hash

    def get_fab(self, fab_hash: str) -> Fab | None:
        """Return a FAB by hash."""
        with self.lock_fab_store:
            if (fab := self.fab_store.get(fab_hash)) is None:
                return None
            # Launch tradeoff: do not recompute content hash on reads; rely on
            # write-time validation and hash-addressed lookup.
            return Fab(
                hash_str=fab.hash_str,
                content=fab.content,
                verifications=dict(fab.verifications),
            )

    def get_app(self, federation_id: str, app_id: str, fab_hash: str) -> Fab | None:
        """Return a FAB only when it matches the federation-app association."""
        if not all((federation_id, app_id, fab_hash)):
            return None
        with self.lock_fab_store, self.lock_federation_app_store:
            app = self.federation_app_store.get((federation_id, app_id))
            fab = self.fab_store.get(fab_hash)
            if app is None or app.fab_hash != fab_hash or fab is None:
                return None
            return Fab(
                hash_str=fab.hash_str,
                content=fab.content,
                verifications=dict(fab.verifications),
            )

    def get_hub_app(
        self, federation_id: str, app_id: str
    ) -> tuple[Fab, datetime] | None:
        """Return the cached Hub FAB and its last update time, if present."""
        with self.lock_fab_store, self.lock_federation_app_store:
            app = self.federation_app_store.get((federation_id, app_id))
            fab = self.fab_store.get(app.fab_hash) if app else None
            if app is None or not app.is_hub_app or fab is None:
                return None
            return (
                Fab(fab.hash_str, fab.content, dict(fab.verifications)),
                app.updated_at,
            )

    def update_hub_app(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        federation_id: str,
        app_id: str,
        previous_fab_hash: str,
        fab_hash: str,
        app_type: str,
    ) -> bool:
        """Update a Hub app if it still points to the previous FAB."""
        key = (federation_id, app_id)
        with self.lock_fab_store, self.lock_federation_app_store:
            app = self.federation_app_store.get(key)
            if (
                app is None
                or not app.is_hub_app
                or app.fab_hash != previous_fab_hash
                or fab_hash not in self.fab_store
            ):
                return False
            self.federation_app_store[key] = replace(
                app, fab_hash=fab_hash, app_type=app_type, updated_at=now()
            )
            return True

    def list_apps(
        self, federation_id: str, limit: int | None = None
    ) -> Sequence[AppInfo]:
        """List apps associated with a federation, newest first."""
        if limit is not None and limit < 0:
            raise AssertionError("`limit` must be >= 0")
        if not federation_id or limit == 0:
            return []
        with self.lock_federation_app_store:
            records = [
                record
                for record in self.federation_app_store.values()
                if record.federation_id == federation_id
            ]
            records.sort(
                key=lambda record: (record.added_at, record.app_id), reverse=True
            )
            if limit is not None:
                records = records[:limit]
            return [
                AppInfo(
                    app_id=record.app_id,
                    fab_hash=record.fab_hash,
                    app_type=record.app_type,
                    is_hub_app=record.is_hub_app,
                    display_name=record.display_name or "",
                    description=record.description or "",
                    color=record.color or "",
                )
                for record in records
            ]

    def list_app_associations(
        self, app_id: str, federation_ids: Sequence[str]
    ) -> Sequence[str]:
        """List the provided federation IDs associated with an app."""
        if not app_id or not federation_ids:
            return []
        if app_id == FLOWER_AGENT_APP_ID:
            return list(federation_ids)
        federation_id_set = set(federation_ids)
        with self.lock_federation_app_store:
            return [
                record.federation_id
                for record in self.federation_app_store.values()
                if record.app_id == app_id and record.federation_id in federation_id_set
            ]

    def delete_app(self, federation_id: str, app_id: str) -> bool:
        """Delete one federation-app association; its FAB remains in state."""
        if not federation_id or not app_id:
            return False
        with self.lock_federation_app_store:
            return (
                self.federation_app_store.pop((federation_id, app_id), None) is not None
            )

    def create_connector(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        federation_id: str | None,
        connector_ref: str,
        credentials_json: str,
        config_json: str,
        created_by: str,
        agent_id: UUID | None = None,
    ) -> int | None:
        """Create a connector owned by a federation or an existing agent."""
        if not connector_ref or not created_by:
            return None
        if (federation_id is None) == (agent_id is None) or federation_id == "":
            return None
        with self.lock_agent_store, self.lock_connector_store:
            if agent_id is not None and self.get_agent(created_by, agent_id) is None:
                return None
            self.connector_id_counter += 1
            connector_id = self.connector_id_counter
            connector = ConnectorRecord(
                connector_id=connector_id,
                federation_id=federation_id,
                agent_id=agent_id,
                connector_ref=connector_ref,
                credentials_json=credentials_json,
                config_json=config_json,
            )
            self.connector_store[connector_id] = connector
        return connector_id

    def get_connectors_by_ref(
        self, federation_id: str, connector_ref: str
    ) -> Sequence[ConnectorRecord]:
        """Return a federation's connectors for one provider."""
        if not federation_id or not connector_ref:
            return []
        with self.lock_connector_store:
            return sorted(
                (
                    connector
                    for connector in self.connector_store.values()
                    if connector.federation_id == federation_id
                    and connector.connector_ref == connector_ref
                ),
                key=lambda connector: connector.connector_id,
            )

    def get_connector_by_id(self, connector_id: int) -> ConnectorRecord | None:
        """Return a connector by ID, if present."""
        with self.lock_connector_store:
            return self.connector_store.get(connector_id)

    def get_connector_tool_permissions(
        self, connector_ids: Sequence[int], agent_id: UUID | None = None
    ) -> dict[int, dict[str, str]]:
        """Return copies of grants for matching connectors under one lock."""
        permissions: dict[int, dict[str, str]] = {}
        with self.lock_connector_store:
            for connector_id in connector_ids:
                connector = self.connector_store.get(connector_id)
                if connector is None or (
                    agent_id is not None and connector.agent_id != agent_id
                ):
                    continue
                permissions[connector_id] = self.connector_tool_permission_store.get(
                    connector_id, {}
                ).copy()
        return permissions

    def set_connector_tool_permissions(
        self, connector_id: int, permissions: dict[str, ConnectorToolGrantMode]
    ) -> bool:
        """Store a batch only while its connector exists."""
        if not permissions:
            return False
        with self.lock_connector_store:
            if connector_id not in self.connector_store:
                return False
            # One lock covers the entire batch and connector deletion.
            self.connector_tool_permission_store.setdefault(connector_id, {}).update(
                {name: mode.value for name, mode in permissions.items()}
            )
            return True

    def get_agent_connectors(self, agent_id: UUID) -> Sequence[ConnectorRecord]:
        """List an agent's connectors in ascending connector ID order."""
        with self.lock_connector_store:
            return sorted(
                (
                    connector
                    for connector in self.connector_store.values()
                    if connector.agent_id == agent_id
                ),
                key=lambda connector: connector.connector_id,
            )

    def update_connector_credentials(
        self,
        connector_id: int,
        current_credentials: str,
        update_credentials: Callable[[], str],
    ) -> str | None:
        """Serialize credential refresh and persist its result atomically."""
        with self.lock_connector_store:
            connector = self.connector_store.get(connector_id)
            if connector is None:
                return None
            if connector.credentials_json != current_credentials:
                return connector.credentials_json
            credentials_json = update_credentials()
            self.connector_store[connector_id] = replace(
                connector, credentials_json=credentials_json
            )
            return credentials_json

    def delete_connector(
        self,
        federation_id: str | None,
        connector_id: int,
        agent_id: UUID | None = None,
    ) -> bool:
        """Delete a connector belonging to the specified federation or agent."""
        if (
            (federation_id is None) == (agent_id is None)
            or federation_id == ""
            or connector_id <= 0
        ):
            return False
        with self.lock_connector_store:
            connector = self.connector_store.get(connector_id)
            if (
                connector is None
                or connector.federation_id != federation_id
                or connector.agent_id != agent_id
            ):
                return False
            del self.connector_store[connector_id]
            # Match the database foreign key cascade when a connection is removed.
            self.connector_tool_permission_store.pop(connector_id, None)
            return True

    def bind_connectors_to_run(self, run_id: int, connector_ids: Sequence[int]) -> bool:
        """Associate connector IDs with a run."""
        if isinstance(connector_ids, (str, bytes)):
            return False
        with self.lock_run_connector_store:
            self.run_connector_store.setdefault(run_id, set()).update(connector_ids)
        return True

    def get_run_connector_ids(self, run_id: int) -> Sequence[int]:
        """Return connector IDs associated with a run."""
        with self.lock_run_connector_store:
            return sorted(self.run_connector_store.get(run_id, set()))

    def create_connector_oauth_session(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        oauth_session_id: str,
        flwr_aid: str,
        federation_id: str | None,
        connector_ref: str,
        state: str,
        redirect_uri: str,
        pkce_verifier: str | None,
        expires_at: datetime,
        agent_id: UUID | None = None,
    ) -> ConnectorOAuthSessionRecord | None:
        """Create and return a connector OAuth session."""
        if (
            not oauth_session_id
            or not flwr_aid
            or not connector_ref
            or expires_at.utcoffset() is None
        ):
            return None
        if (federation_id is None) == (agent_id is None) or federation_id == "":
            return None
        if agent_id is not None and self.get_agent(flwr_aid, agent_id) is None:
            return None
        expires_at = expires_at.astimezone(UTC)
        session = ConnectorOAuthSessionRecord(
            oauth_session_id=oauth_session_id,
            flwr_aid=flwr_aid,
            federation_id=federation_id,
            agent_id=agent_id,
            connector_ref=connector_ref,
            state=state,
            redirect_uri=redirect_uri,
            pkce_verifier=pkce_verifier,
            created_at=now().isoformat(),
            expires_at=expires_at.isoformat(),
            completed_at=None,
        )
        with self.lock_connector_oauth_session_store:
            if oauth_session_id in self.connector_oauth_session_store:
                return None
            self.connector_oauth_session_store[oauth_session_id] = session
        return session

    def get_connector_oauth_session(
        self, oauth_session_id: str, flwr_aid: str
    ) -> ConnectorOAuthSessionRecord | None:
        """Return an account's connector OAuth session, if present."""
        if not oauth_session_id or not flwr_aid:
            return None
        with self.lock_connector_oauth_session_store:
            session = self.connector_oauth_session_store.get(oauth_session_id)
            if session is None or session.flwr_aid != flwr_aid:
                return None
            return session

    def complete_connector_oauth_session(
        self, oauth_session_id: str, flwr_aid: str
    ) -> bool:
        """Mark a pending connector OAuth session as completed."""
        if not oauth_session_id or not flwr_aid:
            return False
        completed_at = now()
        with self.lock_connector_oauth_session_store:
            session = self.connector_oauth_session_store.get(oauth_session_id)
            if (
                session is None
                or session.flwr_aid != flwr_aid
                or session.completed_at is not None
                or datetime.fromisoformat(session.expires_at) <= completed_at
            ):
                return False
            self.connector_oauth_session_store[oauth_session_id] = replace(
                session, completed_at=completed_at.isoformat()
            )
        return True

    def create_space(
        self,
        *,
        space_id: str,
        participants: Sequence[SpaceParticipant],
    ) -> Space:
        """Create a space and its initial membership atomically."""
        validate_space_id(space_id)
        members: list[SpaceParticipant] = []
        for participant in participants:
            if not (participant.flwr_aid or participant.agent_id):
                raise ValueError("Space participants must have a nonempty identity")
            if participant not in members:
                members.append(participant)
        with self.lock_space_store, self.lock_agent_store:
            known_agent_ids = {
                str(agent_id)
                for agents in self.agent_store.values()
                for agent_id in agents
                if agent_id not in self.deleted_agent_store
            }
            if any(
                member.agent_id and member.agent_id not in known_agent_ids
                for member in members
            ):
                raise ValueError("Agent participant does not exist")
            if space_id in self.space_store:
                raise ValueError("Space ID already exists")
            space = Space(
                id=space_id,
                created_at=now().isoformat(),
                participants=members,
            )
            self.space_store[space_id] = space
            self.space_item_store[space_id] = []
            try:
                self.store_event(
                    EventType.SPACE_CREATED,
                    space,
                    [member.flwr_aid for member in members if member.flwr_aid],
                    space_id=space_id,
                )
            except Exception:
                del self.space_store[space_id]
                del self.space_item_store[space_id]
                raise
            return space

    def get_spaces(self, flwr_aid: str) -> Sequence[Space]:
        """List participating spaces newest first, including their latest message."""
        viewer = SpaceParticipant(flwr_aid=flwr_aid)
        with self.lock_space_store, self.lock_agent_store:
            hidden_spaces = {
                agent.default_space_id
                for agents in self.agent_store.values()
                for agent_id, agent in agents.items()
                if agent_id in self.deleted_agent_store
            }
            spaces = []
            for space_id, space in self.space_store.items():
                if viewer not in space.participants or space.id in hidden_spaces:
                    continue
                result = Space()
                result.CopyFrom(space)
                result.latest_message = next(
                    (
                        item.content
                        for item in reversed(self.space_item_store[space_id])
                        if item.type == SpaceItemType.MESSAGE.value
                    ),
                    "",
                )
                spaces.append(result)
            spaces.sort(key=lambda item: item.created_at, reverse=True)
            return spaces

    def store_space_item(
        self,
        space_id: str,
        item_type: SpaceItemType,
        content: str,
        author: SpaceParticipant | None = None,
    ) -> SpaceItem | None:
        """Store a typed item in a Space."""
        _validate_space_item(item_type, content, author)
        with self.lock_space_store:
            space = self.space_store.get(space_id)
            if space is None or (
                author is not None and author not in space.participants
            ):
                return None
            item = SpaceItem(
                id=self.space_item_id_counter + 1,
                space_id=space_id,
                created_at=now().isoformat(),
                content=content,
                type=item_type.value,
            )
            if author is not None:
                item.author.CopyFrom(author)
            self.store_event(EventType.ITEM_CREATED, item, space_id=space_id)
            self.space_item_store[space_id].append(item)
            self.space_item_id_counter = item.id
            return item

    def get_space_items(  # pylint: disable=too-many-arguments
        self,
        space_id: str,
        participant: SpaceParticipant,
        *,
        limit: int = 50,
        before_id: int | None = None,
        after_id: int | None = None,
        unread_only: bool = False,
    ) -> Sequence[SpaceItem] | None:
        """Read items and advance the participant's read cursor."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        if before_id is not None and after_id is not None and after_id >= before_id:
            raise ValueError("after_id must be less than before_id")
        with self.lock_space_store:
            space = self.space_store.get(space_id)
            if space is None or participant not in space.participants:
                return None
            key = (space_id, participant.flwr_aid or UUID(participant.agent_id))
            cursor = self.space_participant_item_cursors.get(key, 0)
            if unread_only:
                after_id = max(cursor, after_id or 0)
            items = [
                item
                for item in self.space_item_store[space_id]
                if (before_id is None or item.id < before_id)
                and (after_id is None or item.id > after_id)
            ]
            page = items[:limit] if after_id is not None else items[-limit:]
            if page:
                self.space_participant_item_cursors[key] = max(cursor, page[-1].id)
            return page

    def get_run_series(  # pylint: disable=too-many-arguments
        self,
        *,
        series_ids: Sequence[int] | None = None,
        federation_ids: Sequence[str] | None = None,
        is_agent: bool | None = None,
        updated_before: str | None = None,
        limit: int | None = None,
    ) -> Sequence[RunSeries]:
        """Return RunSeries metadata, optionally filtered by the given filters."""
        if limit is not None and limit < 0:
            raise AssertionError("`limit` must be >= 0")
        if (
            limit == 0
            or (series_ids is not None and not series_ids)
            or (federation_ids is not None and not federation_ids)
        ):
            return []

        series_id_set = set(series_ids) if series_ids is not None else None
        federation_id_set = set(federation_ids) if federation_ids is not None else None

        with self.lock_run_series_store:
            run_series = []
            for record in self.run_series_store.values():
                if series_id_set is not None and record.series_id not in series_id_set:
                    continue
                if (
                    federation_id_set is not None
                    and record.federation not in federation_id_set
                ):
                    continue
                if (
                    is_agent is not None
                    and (record.series_id in self.agent_run_series_ids) != is_agent
                ):
                    continue
                if updated_before is not None and record.updated_at >= updated_before:
                    continue
                run_series.append(record)
            run_series.sort(key=lambda record: record.updated_at, reverse=True)
            if limit is not None:
                run_series = run_series[:limit]
            return list(run_series)

    def set_run_series_description(self, series_id: int, description: str) -> None:
        """Set the description of an existing RunSeries."""
        normalized = description.strip()
        if not normalized:
            return
        with self.lock_run_series_store:
            run_series = self.run_series_store.get(series_id)
            if run_series is None:
                return
            run_series.description = normalized

    def get_run_series_context(self, series_id: int) -> Context | None:
        """Return the shared Context for the specified RunSeries, if present."""
        with self.lock_run_series_context_store:
            return self.run_series_context_store.get(series_id)

    def get_compacted_contexts(
        self, agent_id: UUID, limit: int = 1, before_context_id: int | None = None
    ) -> Sequence[CompactedContext]:
        """Return an agent's summaries newest first, before an optional ID."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        with self.lock_compacted_context_store:
            contexts = [
                context
                for context in self.compacted_context_store.values()
                if context.agent_id == str(agent_id)
                and (before_context_id is None or context.id < before_context_id)
            ]
            return sorted(contexts, key=lambda context: context.id, reverse=True)[
                :limit
            ]

    def store_compacted_context(
        self,
        agent_id: UUID,
        through_event_id: int,
        text: str,
        token_count: int,
    ) -> None:
        """Store a new summary."""
        with self.lock_compacted_context_store:
            if any(
                context.agent_id == str(agent_id)
                and context.through_event_id == through_event_id
                for context in self.compacted_context_store.values()
            ):
                raise ValueError("Compacted context already exists for this event")

            context = CompactedContext(
                id=self._next_compacted_context_id,
                agent_id=str(agent_id),
                through_event_id=through_event_id,
                text=text,
                token_count=token_count,
                created_at=now().isoformat(),
            )
            self.compacted_context_store[context.id] = context
            self._next_compacted_context_id += 1

    def set_run_series_context(self, series_id: int, context: Context) -> None:
        """Set the shared Context for the specified RunSeries."""
        with self.lock_run_series_context_store:
            self.run_series_context_store[series_id] = context

    def store_run_in_series(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        run_id: int,
        federation_id: str,
        is_agent: bool,
        series_id: int | None,
        description: str | None = None,
    ) -> int | None:
        """Store a run in a run series and return the series ID."""
        with self.lock_run_series_store:
            if series_id is not None:
                # Reuse only an existing run series owned by the requested federation.
                existing = self.run_series_store.get(series_id)
                if existing is None:
                    log(ERROR, "Run series %d not found", series_id)
                    return None
                if existing.federation != federation_id:
                    log(
                        ERROR,
                        "Run series %d belongs to federation %r, not %r",
                        series_id,
                        existing.federation,
                        federation_id,
                    )
                    return None
                run_series = existing
                resolved_series_id = series_id

            else:
                # No series was provided, so create a new one before linking the run.
                new_series_id = generate_rand_int_from_bytes(SERIES_ID_NUM_BYTES)
                if new_series_id in self.run_series_store:
                    return None

                timestamp = now().isoformat()
                run_series = RunSeries(
                    series_id=new_series_id,
                    federation=federation_id,
                    description=description if description is not None else "",
                    created_at=timestamp,
                    updated_at=timestamp,
                )
                self.run_series_store[new_series_id] = run_series
                if is_agent:
                    self.agent_run_series_ids.add(new_series_id)
                resolved_series_id = new_series_id

            # Store the membership last so callers only receive linked series IDs.
            if run_id in run_series.run_ids:
                return None
            run_series.run_ids.append(run_id)
            if series_id is not None:
                run_series.updated_at = now().isoformat()
            return resolved_series_id

    def store_automation(  # pylint: disable=too-many-arguments,too-many-locals
        self,
        *,
        flwr_aid: str,
        agent_id: UUID,
        start_run_request: StartRunRequest,
        next_run_at: str,
        fixed_interval: int | None = None,
        max_runs: int | None = None,
        title: str,
    ) -> Automation:
        """Store an automation and return its metadata."""
        if not start_run_request.user_prompt.strip():
            raise ValueError("Agent automation prompt must be nonempty")
        with self.lock_automation_store, self.lock_space_store:
            # Only a live agent owned by this account can receive scheduled items.
            if self.get_agent(flwr_aid, agent_id) is None:
                raise ValueError("Agent not found.")
            current = now()
            automation_id = self._next_automation_id
            automation = Automation(
                automation_id=automation_id,
                title=title,
                status=AutomationStatus.ACTIVE,
                flwr_aid=flwr_aid,
                created_at=current.isoformat(),
                updated_at=current.isoformat(),
                next_run_at=next_run_at,
                fixed_interval=fixed_interval,
                remaining_runs=max_runs,
                agent_id=str(agent_id),
            )

            stored_request = StartRunRequest()
            stored_request.CopyFrom(start_run_request)
            # Publish before committing the record so event failures leave no schedule.
            self._store_automation_lifecycle_event(
                EventType.AUTOMATION_CREATED, automation
            )
            self.automation_store[automation_id] = AutomationRecord(
                automation=automation, start_run_request=stored_request
            )
            self._next_automation_id += 1
            return automation

    def claim_agent_automation(
        self,
        automation_id: int,
        *,
        previous_next_run_at: str,
        next_run_at: str | None,
    ) -> SpaceItem | None:
        """Claim an occurrence and append its item under the same locks."""
        with self.lock_automation_store, self.lock_space_store, self.lock_agent_store:
            record = self.automation_store.get(automation_id)
            if record is None or not record.automation.HasField("agent_id"):
                return None
            agent = self.get_agent(
                record.automation.flwr_aid, UUID(record.automation.agent_id)
            )
            if agent is None:
                return None
            space_id = agent.default_space_id
            if space_id not in self.space_store:
                return None
            content = record.start_run_request.user_prompt
            if not content.strip():
                raise ValueError("Agent automation prompt must be nonempty")
            item = SpaceItem(
                id=self.space_item_id_counter + 1,
                space_id=agent.default_space_id,
                type=SpaceItemType.AUTOMATION.value,
                created_at=now().isoformat(),
                content=content,
            )
            # Append the claimed item, then complete finite schedules with no runs left.
            if not self.advance_automation(
                automation_id,
                previous_next_run_at=previous_next_run_at,
                next_run_at=next_run_at,
            ):
                return None
            self.store_event(EventType.ITEM_CREATED, item, space_id=space_id)
            self.space_item_store[space_id].append(item)
            self.space_item_id_counter = item.id
            if (
                record.automation.HasField("remaining_runs")
                and record.automation.remaining_runs == 0
            ):
                self.finish_automation(automation_id, status=AutomationStatus.COMPLETED)
            return item

    def list_automations(  # pylint: disable=too-many-arguments,too-many-boolean-expressions
        self,
        *,
        automation_ids: Sequence[int] | None = None,
        agent_ids: Sequence[UUID] | None = None,
        federations: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        due_before: datetime | None = None,
        order_by: Literal["next_run_at", "updated_at", "created_at"],
        limit: int | None = None,
    ) -> Sequence[Automation]:
        """Return automations matching the given filters."""
        if limit is not None and limit < 0:
            raise AssertionError("`limit` must be >= 0")
        if (
            limit == 0
            or (automation_ids is not None and not automation_ids)
            or (agent_ids is not None and not agent_ids)
            or (federations is not None and not federations)
            or (statuses is not None and not statuses)
        ):
            return []

        status_set = set(statuses) if statuses is not None else None
        federation_set = set(federations) if federations is not None else None
        agent_id_set = (
            {str(value) for value in agent_ids} if agent_ids is not None else None
        )
        cutoff = due_before.isoformat() if due_before is not None else None
        with self.lock_automation_store:
            if automation_ids is None:
                candidates = [
                    record.automation for record in self.automation_store.values()
                ]
            else:
                candidates = [
                    self.automation_store[automation_id].automation
                    for automation_id in dict.fromkeys(automation_ids)
                    if automation_id in self.automation_store
                ]

            automations: list[Automation] = []
            for automation in candidates:
                # Apply agent and federation filters.
                if (
                    agent_id_set is not None and automation.agent_id not in agent_id_set
                ) or (
                    federation_set is not None
                    and automation.federation not in federation_set
                ):
                    continue

                # Apply status filter.
                if status_set is not None and automation.status not in status_set:
                    continue

                # Apply due time filter.
                if cutoff is not None and automation.next_run_at > cutoff:
                    continue
                # Finite automations with no remaining runs are already claimed.
                if (
                    cutoff is not None
                    and automation.HasField("remaining_runs")
                    and automation.remaining_runs == 0
                ):
                    continue

                automations.append(automation)

            # Match SQL's ID tie-breaker; only updates sort newest first.
            automations.sort(
                key=attrgetter(order_by, "automation_id"),
                reverse=order_by == "updated_at",
            )
            if limit is not None:
                automations = automations[:limit]
            # Keep later claims from changing the due times seen by this caller.
            return [copy(automation) for automation in automations]

    def stop_automation(self, automation_id: int) -> bool:
        """Stop an active automation."""
        with self.lock_automation_store, self.lock_space_store:
            record = self.automation_store.get(automation_id)
            if record is None or record.automation.status != AutomationStatus.ACTIVE:
                return False

            stopped_at = now().isoformat()
            # Stage metadata until its event is saved under the same locks.
            automation = copy(record.automation)
            automation.status = AutomationStatus.STOPPED
            automation.updated_at = stopped_at
            automation.stopped_at = stopped_at
            self._store_automation_lifecycle_event(
                EventType.AUTOMATION_UPDATED, automation
            )
            record.automation.CopyFrom(automation)
            return True

    def advance_automation(
        self,
        automation_id: int,
        *,
        previous_next_run_at: str,
        next_run_at: str | None,
    ) -> bool:
        """Advance an active automation occurrence."""
        with self.lock_automation_store, self.lock_space_store:
            record = self.automation_store.get(automation_id)
            if (
                record is None
                or record.automation.status != AutomationStatus.ACTIVE
                or record.automation.next_run_at != previous_next_run_at
                or (
                    record.automation.HasField("remaining_runs")
                    and record.automation.remaining_runs == 0
                )
            ):
                return False

            if next_run_at is None and (
                not record.automation.HasField("remaining_runs")
                or record.automation.remaining_runs > 1
            ):
                return False

            # Publish the claimed occurrence's next time and remaining count together.
            automation = copy(record.automation)
            automation.updated_at = now().isoformat()

            if automation.HasField("remaining_runs"):
                automation.remaining_runs = max(automation.remaining_runs - 1, 0)

            if next_run_at is not None:
                automation.next_run_at = next_run_at
            self._store_automation_lifecycle_event(
                EventType.AUTOMATION_UPDATED, automation
            )
            record.automation.CopyFrom(automation)
            return True

    def finish_automation(
        self,
        automation_id: int,
        *,
        status: Literal[AutomationStatus.COMPLETED, AutomationStatus.FAILED],
    ) -> bool:
        """Finish an active automation with a terminal status."""
        with self.lock_automation_store, self.lock_space_store:
            record = self.automation_store.get(automation_id)
            if record is None or record.automation.status != AutomationStatus.ACTIVE:
                return False
            if status == AutomationStatus.COMPLETED and (
                not record.automation.HasField("remaining_runs")
                or record.automation.remaining_runs != 0
            ):
                return False

            # Keep terminal metadata and its feed update visible together.
            automation = copy(record.automation)
            automation.status = status
            automation.updated_at = now().isoformat()
            self._store_automation_lifecycle_event(
                EventType.AUTOMATION_UPDATED, automation
            )
            record.automation.CopyFrom(automation)
            return True

    def add_task_log(self, task_id: int, log_message: str) -> None:
        """Add a log entry to the task logs for the specified `task_id`."""
        with self.lock_task_store:
            if task_id not in self.task_store:
                raise ValueError(f"Task {task_id} not found")
        with self.log_lock:
            timestamp = now().timestamp()
            task_logs = self.task_logs.setdefault(task_id, [])
            task_logs.append((timestamp, log_message))

    def get_task_log(
        self, task_id: int, after_timestamp: float | None
    ) -> tuple[str, float]:
        """Get task logs for the specified `task_id`."""
        # We don't check if the task exists before querying logs because the Control API
        # handler validates access to the associated run before reading logs.

        with self.log_lock:
            task_logs = self.task_logs.get(task_id, [])
            if after_timestamp is None:
                after_timestamp = 0.0
            timestamps = [timestamp for timestamp, _ in task_logs]
            # Polling is strict-after: entries at the checkpoint timestamp have
            # already been delivered, so resume after the rightmost equal value.
            index = bisect_right(timestamps, after_timestamp)
            latest_timestamp = task_logs[-1][0] if index < len(task_logs) else 0.0
            return "".join(log for _, log in task_logs[index:]), latest_timestamp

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
        """Create a task and return its ID."""
        with self.lock_task_store:
            if requesting_task_id is not None:
                requesting_task = self.task_store.get(requesting_task_id)
                if (
                    requesting_task is None
                    or requesting_task.status.status == Status.FINISHED
                ):
                    return None

            task_id = generate_rand_int_from_bytes(TASK_ID_NUM_BYTES)

            task = Task(
                task_id=task_id,
                type=task_type,
                run_id=run_id,
                space_id=space_id or "",
                status=TaskStatus(status=Status.PENDING, sub_status="", details=""),
                pending_at=now().isoformat(),
                fab_hash=fab_hash,
                model_ref=model_ref,
                connector_ref=connector_ref,
                connector_id=connector_id,
            )

            self.task_store[task_id] = task
            self._store_task_lifecycle_event(EventType.TASK_CREATED, task)
            return task_id

    def get_tasks(  # pylint: disable=too-many-arguments
        self,
        *,
        task_ids: Sequence[int] | None = None,
        run_ids: Sequence[int] | None = None,
        statuses: Sequence[str] | None = None,
        exclude_empty_connectors: bool = False,
        order_by: Literal["pending_at"] | None = None,
        ascending: bool = True,
        limit: int | None = None,
    ) -> Sequence[Task]:
        """Retrieve information about tasks based on the specified filters."""
        if order_by not in (None, "pending_at"):
            raise AssertionError("`order_by` must be 'pending_at' or None")

        if limit is not None and limit < 0:
            raise AssertionError("`limit` must be >= 0")

        if isinstance(statuses, str):
            raise ValueError("`statuses` must be a sequence of strings")

        with self.lock_task_store:
            # Expire non-responsive tasks before getting tasks
            self._cleanup_expired_task_tokens_locked()

            matched_task_ids = set(self.task_store.keys())

            if task_ids is not None:
                if not task_ids:
                    return []
                matched_task_ids &= set(task_ids)

            if run_ids is not None:
                if not run_ids:
                    return []
                run_id_set = set(run_ids)
                matched_task_ids &= {
                    task_id
                    for task_id in matched_task_ids
                    if self.task_store[task_id].run_id in run_id_set
                }

            if statuses is not None:
                if not statuses:
                    return []
                status_set = set(statuses)
                matched_task_ids &= {
                    task_id
                    for task_id in matched_task_ids
                    if self.task_store[task_id].status.status in status_set
                }

            tasks = [self.task_store[task_id] for task_id in matched_task_ids]
            if exclude_empty_connectors and tasks:
                # Scan the queue once before ordering and limiting the candidates.
                with self.lock_task_message_store:
                    destinations = set(
                        self._live_message_destinations(now().timestamp())
                    )
                tasks = [
                    task
                    for task in tasks
                    if task.type != TaskType.CONNECTOR or task.task_id in destinations
                ]

            if order_by is not None:
                tasks = sorted(
                    tasks,
                    key=lambda task: task.pending_at,
                    reverse=not ascending,
                )

            if limit is not None:
                tasks = tasks[:limit]

            return [_copy_task(task) for task in tasks]

    def add_task_usage(self, task_id: int, usage: TaskUsage) -> None:
        """Record usage for the specified task."""
        with self.lock_task_store:
            task = self.task_store.get(task_id)
            if task is None:
                return
            run_id = task.run_id

        with self.lock_task_usage_store:
            usage_id = self._next_task_usage_id
            self.task_usage_store[usage_id] = TaskUsageRecord(
                id=usage_id,
                task_id=task_id,
                run_id=run_id,
                usage=usage,
                created_at=now(),
                reported_at=None,
            )
            self._next_task_usage_id += 1

    def get_task_usage(
        self,
        *,
        run_ids: Sequence[int] | None = None,
        task_ids: Sequence[int] | None = None,
    ) -> Sequence[TaskUsage]:
        """Retrieve task usage records based on the specified filters."""
        if (run_ids is not None and not run_ids) or (
            task_ids is not None and not task_ids
        ):
            return []

        with self.lock_task_usage_store:
            records = sorted(
                self.task_usage_store.values(), key=lambda record: record.id
            )
            if run_ids is not None:
                records = [record for record in records if record.run_id in run_ids]
            if task_ids is not None:
                records = [record for record in records if record.task_id in task_ids]
            return [record.usage for record in records]

    def claim_task(self, task_id: int) -> str | None:
        """Atomically claim a pending task."""
        token = secrets.token_hex(FLWR_TASK_TOKEN_LENGTH)
        with self.lock_task_store, self.lock_task_message_store:
            task = self.task_store.get(task_id)
            if task is None or task_id in self.task_token_store:
                return None
            if task.status.status != Status.PENDING:
                return None

            claimed_at = now()
            # A connector uses one worker slot to handle its queued request.
            if task.type == TaskType.CONNECTOR:
                destinations = self._live_message_destinations(claimed_at.timestamp())
                if task_id not in destinations:
                    return None

            # Claiming moves the task into STARTING and records the heartbeat state.
            task.starting_at = claimed_at.isoformat()
            task.status.CopyFrom(
                TaskStatus(status=Status.STARTING, sub_status="", details="")
            )
            self.task_token_store[task_id] = TokenRecord(
                token=token,
                active_until=claimed_at + timedelta(seconds=HEARTBEAT_DEFAULT_INTERVAL),
            )
            self.task_token_to_task_id[token] = task_id
            self._store_task_lifecycle_event(EventType.TASK_UPDATED, task)
            return token

    def activate_task(self, task_id: int) -> bool:
        """Move a task from starting to running."""
        with self.lock_task_store:
            # Expire non-responsive tasks before transitioning task status.
            self._cleanup_expired_task_tokens_locked()

            # Transition task from STARTING -> RUNNING.
            task = self.task_store.get(task_id)
            if task is None or task.status.status != Status.STARTING:
                return False

            activated_at = now()
            task.running_at = activated_at.isoformat()
            task.status.CopyFrom(
                TaskStatus(status=Status.RUNNING, sub_status="", details="")
            )
            record = self.task_token_store.get(task_id)
            if record is not None:
                record.active_until = activated_at + timedelta(
                    seconds=HEARTBEAT_PATIENCE * HEARTBEAT_DEFAULT_INTERVAL
                )
            self._store_task_lifecycle_event(EventType.TASK_UPDATED, task)
            return True

    def finish_task(self, task_id: int, sub_status: str, details: str) -> bool:
        """Move an unfinished task to finished."""
        if sub_status not in (SubStatus.COMPLETED, SubStatus.STOPPED, SubStatus.FAILED):
            err = f"Invalid sub_status '{sub_status}' for finishing task {task_id}"
            log(ERROR, err)
            return False

        with self.lock_task_store:
            # Expire non-responsive tasks before transitioning task status.
            self._cleanup_expired_task_tokens_locked()

            # Transition task to FINISHED
            task = self.task_store.get(task_id)
            if task is None or task.status.status == Status.FINISHED:
                return False

            if sub_status == SubStatus.COMPLETED:
                # Only allow transition to COMPLETED if currently RUNNING
                if task.status.status != Status.RUNNING:
                    return False

            task.finished_at = now().isoformat()
            task.status.CopyFrom(
                TaskStatus(
                    status=Status.FINISHED, sub_status=sub_status, details=details
                )
            )

            # Revoke any existing task token now that the task is finished.
            if (record := self.task_token_store.pop(task_id, None)) is not None:
                self.task_token_to_task_id.pop(record.token, None)
            self._store_task_lifecycle_event(EventType.TASK_UPDATED, task)
            # Notify extensions only after a successful terminal transition.
            self._notifier.on_task_finished(task)
            return True

    def acknowledge_task_heartbeat(self, task_id: int) -> bool:
        """Extend heartbeat state for the claimed task."""
        with self.lock_task_store:
            # Heartbeats are accepted only for starting and running tasks
            self._cleanup_expired_task_tokens_locked()
            task = self.task_store.get(task_id)
            record = self.task_token_store.get(task_id)
            if task is None or record is None or task.status.status == Status.FINISHED:
                return False

            ttl = timedelta(seconds=HEARTBEAT_PATIENCE * HEARTBEAT_DEFAULT_INTERVAL)
            record.active_until = now() + ttl
            return True

    def get_task_by_token(self, token: str) -> Task | None:
        """Return the task associated with the task token, if valid."""
        with self.lock_task_store:
            # Resolve tokens after cleanup so callers never receive expired claims.
            self._cleanup_expired_task_tokens_locked()
            task_id = self.task_token_to_task_id.get(token)
            if task_id is None:
                return None
            return _copy_task(self.task_store[task_id])

    def store_task_message(  # pylint: disable=too-many-return-statements
        self, message: Message
    ) -> bool:
        """Store one task-addressed Message."""
        message_id = message.metadata.message_id
        if validate_task_message(message, self.get_node_id()):
            return False
        src_task_id = cast(int, message.metadata.src_task_id)
        dst_task_id = cast(int, message.metadata.dst_task_id)

        with self.lock_task_store, self.lock_task_message_store:
            self._cleanup_expired_task_tokens_locked()
            self._cleanup_invalid_task_messages_locked(now().timestamp())
            src_task = self.task_store.get(src_task_id)
            dst_task = self.task_store.get(dst_task_id)
            if src_task is None or dst_task is None:
                return False
            if src_task.run_id != dst_task.run_id:
                log(
                    ERROR,
                    "Cannot store message: source task %d and destination task %d "
                    "belong to different runs.",
                    src_task_id,
                    dst_task_id,
                )
                return False
            if message.metadata.run_id != src_task.run_id:
                log(
                    ERROR,
                    "Cannot store message for task %s: message run ID %d "
                    "does not match task run ID %d.",
                    message_id,
                    message.metadata.run_id,
                    src_task.run_id,
                )
                return False
            if dst_task.status.status == Status.FINISHED:
                return False

            if message_id in self.task_message_store:
                return False
            self.task_message_store[message_id] = message
            return True

    def get_task_message(
        self,
        *,
        dst_task_ids: Sequence[int] | None = None,
        src_task_ids: Sequence[int] | None = None,
        limit: int | None = None,
        order_by: Literal["created_at"] | None = None,
    ) -> Sequence[Message]:
        """Retrieve undelivered task-addressed Messages."""
        if order_by not in (None, "created_at"):
            raise AssertionError("`order_by` must be 'created_at' or None")
        if limit is not None and limit < 0:
            raise AssertionError("`limit` must be >= 0")
        if limit == 0:
            return []
        if dst_task_ids is not None and not dst_task_ids:
            return []
        if src_task_ids is not None and not src_task_ids:
            return []

        with self.lock_task_store, self.lock_task_message_store:
            self._cleanup_expired_task_tokens_locked()
            current = now().timestamp()
            self._cleanup_invalid_task_messages_locked(current)

            # Filter by task IDs
            dst_task_id_set = set(dst_task_ids) if dst_task_ids is not None else None
            src_task_id_set = set(src_task_ids) if src_task_ids is not None else None
            selected_messages = [
                msg
                for msg in self.task_message_store.values()
                if (
                    dst_task_id_set is None
                    or msg.metadata.dst_task_id in dst_task_id_set
                )
                and (
                    src_task_id_set is None
                    or msg.metadata.src_task_id in src_task_id_set
                )
            ]

            # Apply requested sort order
            if order_by == "created_at":
                selected_messages.sort(key=lambda msg: msg.metadata.created_at)

            # Apply limit
            if limit is not None:
                selected_messages = selected_messages[:limit]

            # Delete selected messages from storage
            for msg in selected_messages:
                del self.task_message_store[msg.metadata.message_id]

        return selected_messages

    def store_task_events(
        self,
        events: Sequence[TaskEvent],
    ) -> bool:
        """Store task-produced run events."""
        if not events:
            return False

        try:
            for event in events:
                validate_task_event_data(event.data)
        except ValueError:
            return False

        with self.lock_task_event_store:
            current = now().isoformat()
            for event in events:
                task_events = self.task_event_store.setdefault(event.run_id, [])
                event.id = self._next_task_event_id
                event.timestamp = current
                task_events.append(event)
                self._next_task_event_id += 1

        return True

    def get_task_events(  # pylint: disable=too-many-arguments
        self,
        *,
        run_ids: Sequence[int] | None = None,
        space_id: str | None = None,
        task_ids: Sequence[int] | None = None,
        after_task_event_id: int | None = None,
        before_task_event_id: int | None = None,
        event_types: Sequence[str] | None = None,
        last_n: int | None = None,
    ) -> Sequence[TaskEvent]:
        """Return task-produced run events matching the filters."""
        if last_n is not None and last_n < 0:
            raise ValueError("last_n must be non-negative")
        if space_id is not None:
            space_run_ids = set(self._get_run_ids_for_space(space_id))
            run_ids = list(
                space_run_ids
                if run_ids is None
                else space_run_ids.intersection(run_ids)
            )
        cursor = after_task_event_id if after_task_event_id is not None else 0
        with self.lock_task_event_store:
            if run_ids is not None and not run_ids:
                return []

            run_id_set = set(run_ids) if run_ids is not None else None
            if run_id_set is not None:
                events = [
                    event
                    for requested_run_id in run_id_set
                    for event in self.task_event_store.get(requested_run_id, [])
                ]
            else:
                events = [
                    event
                    for task_events in self.task_event_store.values()
                    for event in task_events
                ]

        task_id_set = set(task_ids) if task_ids is not None else None
        matching = [
            event
            for event in sorted(events, key=lambda event: event.id)
            if event.id > cursor
            and (before_task_event_id is None or event.id < before_task_event_id)
            and (event_types is None or event.event in event_types)
            and (run_id_set is None or event.run_id in run_id_set)
            and (task_id_set is None or event.task_id in task_id_set)
        ]
        return matching[-last_n:] if last_n else matching

    def _cleanup_expired_task_tokens_locked(self) -> None:
        """Remove expired task tokens.

        Callers must acquire `lock_task_store` before calling this method.
        Expired starting tasks are moved back to pending. Expired running tasks
        are marked as finished with a failed status. Tokens are removed in both
        cases.
        """
        current = now()
        expired_tasks: list[Task] = []
        pending_tasks: list[Task] = []
        for task_id, record in list(self.task_token_store.items()):
            if record.active_until < current:
                task = self.task_store.get(task_id)
                if task and task.status.status == Status.STARTING:
                    task.starting_at = ""
                    task.status.CopyFrom(
                        TaskStatus(status=Status.PENDING, sub_status="", details="")
                    )
                    pending_tasks.append(task)
                elif task and task.status.status == Status.RUNNING:
                    task.finished_at = record.active_until.isoformat()
                    task.status.CopyFrom(
                        TaskStatus(
                            status=Status.FINISHED,
                            sub_status=SubStatus.FAILED,
                            details="No heartbeat received from the task",
                        )
                    )
                    expired_tasks.append(_copy_task(task))
                del self.task_token_store[task_id]
                self.task_token_to_task_id.pop(record.token, None)

        for task in pending_tasks + expired_tasks:
            self._store_task_lifecycle_event(EventType.TASK_UPDATED, task)
        # Launch retries stay pending; only terminal expirations notify extensions.
        for task in expired_tasks:
            self._notifier.on_task_finished(task)
        if expired_tasks:
            self._on_task_tokens_expired(expired_tasks)

    def _live_message_destinations(self, current: float) -> Iterator[int | None]:
        """Yield destinations of unexpired messages while the queue lock is held."""
        for message in self.task_message_store.values():
            if message.metadata.created_at + message.metadata.ttl > current:
                yield message.metadata.dst_task_id

    def _cleanup_invalid_task_messages_locked(self, current: float) -> None:
        """Remove expired Messages and Messages for invalid destination tasks."""
        for message_id, message in list(self.task_message_store.items()):
            dst_task_id = message.metadata.dst_task_id
            if dst_task_id is None:
                del self.task_message_store[message_id]
                continue

            dst_task = self.task_store.get(dst_task_id)
            if (
                dst_task is None
                or dst_task.status.status == Status.FINISHED
                or message.metadata.created_at + message.metadata.ttl <= current
            ):
                del self.task_message_store[message_id]

    def _on_task_tokens_expired(self, tasks: list[Task]) -> None:
        """Handle cleanup of expired task tokens.

        Override in subclasses to add custom cleanup logic.

        Parameters
        ----------
        tasks : list[Task]
            Copies of tasks whose claims expired and were marked FINISHED:FAILED.
        """

    def reserve_nonce(self, namespace: str, nonce: str, expires_at: float) -> bool:
        """Atomically reserve a nonce in a namespace."""
        if namespace == "" or nonce == "":
            return False
        with self.lock_nonce_store:
            self._cleanup_expired_nonces()
            key = (namespace, nonce)
            if key in self.nonce_store:
                return False
            self.nonce_store[key] = expires_at
            return True

    def _cleanup_expired_nonces(self) -> None:
        """Delete nonce reservations that are no longer active."""
        current = now().timestamp()
        for key, expires_at in list(self.nonce_store.items()):
            if expires_at < current:
                del self.nonce_store[key]


def _copy_task(task: Task) -> Task:
    """Return a protobuf snapshot that can be mutated independently of stored state."""
    snapshot = Task()
    snapshot.CopyFrom(task)
    return snapshot
