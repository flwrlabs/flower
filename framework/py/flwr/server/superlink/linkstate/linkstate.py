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
"""Abstract base class LinkState."""


import abc
from collections.abc import Collection, Sequence
from uuid import UUID

from google.protobuf.struct_pb2 import Struct  # pylint: disable=E0611

from flwr.app import Message
from flwr.app.user_config import UserConfig
from flwr.common.constant import SUPERLINK_NODE_ID, Status, SubStatus
from flwr.proto.control_pb2 import Agent, Notification  # pylint: disable=E0611
from flwr.proto.federation_config_pb2 import SimulationConfig  # pylint: disable=E0611
from flwr.proto.node_pb2 import NodeInfo  # pylint: disable=E0611
from flwr.proto.space_pb2 import SpaceParticipant  # pylint: disable=E0611
from flwr.proto.task_pb2 import Task, TaskEvent  # pylint: disable=E0611
from flwr.supercore.constant import TaskType
from flwr.supercore.corestate import CoreState
from flwr.supercore.run import RunStatus
from flwr.superlink.federation import FederationManager

from .utils import create_run_context


class LinkState(CoreState):  # pylint: disable=R0904
    """Abstract LinkState."""

    def get_node_id(self) -> int:
        """Return the SuperLink node ID."""
        return SUPERLINK_NODE_ID

    def _agent_activity_notification(self, task: Task) -> Notification | None:
        """Build an owner notification for a terminal Space AgentApp primary task."""
        # Child tasks and user-requested stops do not represent completed activity.
        if (
            task.type != TaskType.AGENT_APP
            or not task.space_id
            or task.status.status != Status.FINISHED
            or task.status.sub_status not in (SubStatus.COMPLETED, SubStatus.FAILED)
        ):
            return None
        runs = self.get_run(run_ids=[task.run_id])
        if not runs:
            return None
        run = runs[0]
        if run.primary_task_id != task.task_id or not run.agent_id:
            return None

        # Struct stores numbers as doubles, so keep uint64 IDs as strings.
        data = Struct()
        data.update(
            {
                "agent_id": str(run.agent_id),
                "space_id": task.space_id,
                "run_id": str(task.run_id),
            }
        )

        # Space run admission records the Agent owner as the run's account.
        failed = task.status.sub_status == SubStatus.FAILED
        return Notification(
            author=SpaceParticipant(agent_id=str(run.agent_id)),
            recipient_flwr_aid=run.flwr_aid,
            type="agent.activity_error" if failed else "agent.activity_finished",
            title="Agent activity error" if failed else "Agent activity finished",
            body=(
                "Your agent encountered an error."
                if failed
                else "Your agent finished its activity."
            ),
            data=data,
        )

    @property
    @abc.abstractmethod
    def federation_manager(self) -> FederationManager:
        """Return the FederationManager instance."""

    def _check_message_policy(self, messages: Sequence[Message]) -> list[bool]:
        """Check run and federation policy in input order without changing state.

        Run and federation lookup errors propagate to the caller.
        All run and membership lookups are scoped to this batch.
        """
        # Avoid lookups when there are no messages to check.
        if not messages:
            return []

        # Fetch distinct runs once and retain only those that can exchange messages.
        run_ids = sorted({message.metadata.run_id for message in messages})
        runs = {
            run.run_id: run
            for run in self.get_run(run_ids=run_ids)
            if run.status.status in (Status.PENDING, Status.STARTING, Status.RUNNING)
        }

        # Merge node IDs by federation to share membership checks across runs.
        federation_nodes: dict[str, set[int]] = {}
        for message in messages:
            if (run := runs.get(message.metadata.run_id)) is not None:
                if not run.federation_id:
                    continue
                federation_nodes.setdefault(run.federation_id, set()).update(
                    (message.metadata.src_node_id, message.metadata.dst_node_id)
                )

        # Filter node IDs once per federation, delegating SuperLink address rules.
        for federation_id, node_ids in federation_nodes.items():
            federation_nodes[federation_id] = self.federation_manager.filter_nodes(
                node_ids, federation_id
            )

        # Preserve input order and require both nodes to belong to the federation.
        results: list[bool] = []
        for message in messages:
            run = runs.get(message.metadata.run_id)
            if run is None:
                results.append(False)
                continue
            node_ids = {message.metadata.src_node_id, message.metadata.dst_node_id}
            if not run.federation_id:
                results.append(node_ids == {SUPERLINK_NODE_ID})
            else:
                results.append(node_ids <= federation_nodes[run.federation_id])
        return results

    def store_messages(self, messages: Sequence[Message]) -> list[bool]:
        """Store messages allowed by run and federation policy in input order."""
        # Concrete LinkStates put their CoreState implementation next in the MRO.
        allowed = self._check_message_policy(messages)
        results = iter(
            super().store_messages(  # type: ignore[safe-super]
                [msg for msg, ok in zip(messages, allowed, strict=True) if ok]
            )
        )
        return [next(results) if ok else False for ok in allowed]

    def get_messages(
        self,
        *,
        dst_node_id: int,
        run_id: int | None = None,
        reply_to_message_ids: Collection[str] | None = None,
        limit: int | None = None,
    ) -> list[Message]:
        """Get candidates, cancelling policy rejections without refilling the batch."""
        messages = super().get_messages(  # type: ignore[safe-super]
            dst_node_id=dst_node_id,
            run_id=run_id,
            reply_to_message_ids=reply_to_message_ids,
            limit=limit,
        )
        allowed = self._check_message_policy(messages)
        rejected_ids = [
            msg.metadata.message_id
            for msg, ok in zip(messages, allowed, strict=True)
            if not ok
        ]
        if rejected_ids:
            self.cancel_messages(message_ids=rejected_ids)
        return [msg for msg, ok in zip(messages, allowed, strict=True) if ok]

    def cleanup_run(self, run_id: int) -> None:
        """Clean up run-scoped messages and objects."""
        self.cancel_messages(run_id=run_id)
        self.object_store.delete_objects_in_run(run_id)
        self.delete_sessions_in_run(run_id)

    @abc.abstractmethod
    def stop_run(self, run_id: int) -> bool:
        """Stop a run and clean up run-scoped messages and objects.

        Returns True if at least one unfinished task in the run transitioned to
        stopped, otherwise False.
        """

    @abc.abstractmethod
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

    @abc.abstractmethod
    def delete_node(self, owner_aid: str, node_id: int) -> None:
        """Remove `node_id` from the link state."""

    @abc.abstractmethod
    def activate_node(self, node_id: int, heartbeat_interval: float) -> bool:
        """Activate the node with the specified `node_id`.

        Transitions the node status to "online". The transition will fail
        if the current status is not "registered" or "offline".

        Parameters
        ----------
        node_id : int
            The identifier of the node to activate.
        heartbeat_interval : float
            The interval (in seconds) from the current timestamp within which
            the next heartbeat from this node is expected to be received.

        Returns
        -------
        bool
            True if the status transition was successful, False otherwise.
        """

    @abc.abstractmethod
    def deactivate_node(self, node_id: int) -> bool:
        """Deactivate the node with the specified `node_id`.

        Transitions the node status to "offline". The transition will fail
        if the current status is not "online".

        Parameters
        ----------
        node_id : int
            The identifier of the node to deactivate.

        Returns
        -------
        bool
            True if the status transition was successful, False otherwise.
        """

    @abc.abstractmethod
    def get_nodes(self, run_id: int) -> set[int]:
        """Retrieve all currently stored node IDs as a set.

        Constraints
        -----------
        If the provided `run_id` does not exist or has no matching nodes,
        an empty `Set` MUST be returned.
        """

    @abc.abstractmethod
    def get_node_id_by_public_key(self, public_key: bytes) -> int | None:
        """Get `node_id` for the specified `public_key` if it exists and is not deleted.

        Parameters
        ----------
        public_key : bytes
            The public key of the node whose information is to be retrieved.

        Returns
        -------
        Optional[int]
            The `node_id` associated with the specified `public_key` if it exists
            and is not deleted; otherwise, `None`.
        """

    @abc.abstractmethod
    def get_node_info(
        self,
        *,
        node_ids: Sequence[int] | None = None,
        owner_aids: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
    ) -> Sequence[NodeInfo]:
        """Retrieve information about nodes based on the specified filters.

        If a filter is set to None, it is ignored.
        If multiple filters are provided, they are combined using AND logic.

        Parameters
        ----------
        node_ids : Optional[Sequence[int]] (default: None)
            Sequence of node IDs to filter by. If a sequence is provided,
            it is treated as an OR condition.
        owner_aids : Optional[Sequence[str]] (default: None)
            Sequence of owner account IDs to filter by. If a sequence is provided,
            it is treated as an OR condition.
        statuses : Optional[Sequence[str]] (default: None)
            Sequence of node status values (e.g., "created", "activated")
            to filter by. If a sequence is provided, it is treated as an OR condition.

        Returns
        -------
        Sequence[NodeInfo]
            A sequence of NodeInfo objects representing the nodes matching
            the specified filters.
        """

    @abc.abstractmethod
    def create_run(  # pylint: disable=R0913, R0914, R0917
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
        """Create a new run.

        Parameters
        ----------
        fab_id : str | None
            The ID of the FAB, of format `<publisher>/<app-name>`.
        fab_version : str | None
            The version of the FAB.
        fab_hash : str | None
            The SHA256 hex hash of the FAB.
        override_config : UserConfig
            Configuration overrides for the run config.
        federation_id : str | None
            The federation ID for a legacy run. Must be None for a Space run.
        federation_config : SimulationConfig | None
            Optional resolved federation configuration for the run.
        flwr_aid : str | None
            Flower Account ID of the creator. Agent-bound Space runs use the
            executing agent's owner.
        primary_task_type : str
            The type of the primary task to create for the run.
        series_id : int | None (default: None)
            Optional run series ID. If `None`, a new run series is created for
            the federation. If set, the series must already exist and belong to
            the federation.
        series_description : str | None (default: None)
            Optional description for a newly created run series. Ignored when
            `series_id` refers to an existing run series. `None` means no
            description was provided; an empty string is an explicit description.
        connector_ids : Sequence[int] (default: ())
            Connector IDs the run is allowed to invoke.
        initial_task_event : TaskEvent | None (default: None)
            Event to store atomically before the pending primary task is visible.
        user_prompt : str | None (default: None)
            User prompt to store as a Message for an AgentApp run.
            Ignored for other primary task types and when `None`.
        space_id : str | None (default: None)
            Space for an AgentApp run with a fresh context. Cannot be combined
            with federation configuration, a series, or federation connectors.
        agent_id : UUID | None (default: None)
            Executing agent assigned by the server for a Space run. Creation
            returns 0 unless the agent participates, has no open Run, and its
            app matches the resolved FAB. The FAB must already be stored.
        trigger_item_id : int | None (default: None)
            ID of the Space item that triggered the run, if applicable.

        Returns
        -------
        int
            The new run ID, or 0 if creation fails or the agent is ineligible.

        Notes
        -----
        This method will not verify if the account has permission to create
        a run in the federation or space. Invalid scope combinations or missing
        FABs for agent-bound runs raise ValueError.
        """

    @abc.abstractmethod
    def get_agent_run_candidates(
        self, *, limit: int | None = None
    ) -> Sequence[tuple[str, Agent, int]]:
        """Find agents with unread items and no open Run.

        Parameters
        ----------
        limit : int | None (default: None)
            Maximum number of Space/agent pairs to return; None returns all.

        Returns
        -------
        Sequence[tuple[str, Agent, int]]
            Eligible Space IDs, agents, and triggering item IDs. This does not
            advance read cursors.
        """

    @abc.abstractmethod
    def get_federation_config(self, run_id: int) -> SimulationConfig | None:
        """Get the resolved federation configuration for the specified `run_id`."""

    @abc.abstractmethod
    def get_run_status(self, run_ids: set[int]) -> dict[int, RunStatus]:
        """Retrieve the statuses for the specified runs.

        Parameters
        ----------
        run_ids : set[int]
            A set of run identifiers for which to retrieve statuses.

        Returns
        -------
        dict[int, RunStatus]
            A dictionary mapping each valid run ID to its corresponding status.

        Notes
        -----
        Only valid run IDs that exist in the State will be included in the returned
        dictionary. If a run ID is not found, it will be omitted from the result.
        """

    @abc.abstractmethod
    def acknowledge_node_heartbeat(
        self, node_id: int, heartbeat_interval: float
    ) -> bool:
        """Acknowledge a heartbeat received from a node.

        A node is considered online as long as it sends heartbeats within
        the tolerated interval: HEARTBEAT_PATIENCE × heartbeat_interval.
        HEARTBEAT_PATIENCE = N allows for N-1 missed heartbeat before
        the node is marked as offline.

        Parameters
        ----------
        node_id : int
            The `node_id` from which the heartbeat was received.
        heartbeat_interval : float
            The interval (in seconds) from the current timestamp within which the next
            heartbeat from this node must be received. This acts as a hard deadline to
            ensure an accurate assessment of the node's availability.

        Returns
        -------
        is_acknowledged : bool
            True if the heartbeat is successfully acknowledged; otherwise, False.
        """

    @abc.abstractmethod
    def store_traffic(self, run_id: int, *, bytes_sent: int, bytes_recv: int) -> None:
        """Store traffic data for the specified `run_id`.

        Parameters
        ----------
        run_id : int
            The identifier of the run for which to store traffic data.
        bytes_sent : int
            The number of bytes pulled by SuperNodes from the SuperLink to add to the
            run's total.
        bytes_recv : int
            The number of bytes received by SuperLink from SuperNodes to add to the
            run's total.
        """

    @abc.abstractmethod
    def add_clientapp_runtime(self, run_id: int, runtime: float) -> None:
        """Add ClientApp runtime to the cumulative total for the specified `run_id`.

        This method accumulates the runtime by adding the provided value to the
        existing total runtime for the run. Multiple ClientApps can contribute
        to the same run's total runtime.

        Parameters
        ----------
        run_id : int
            The identifier of the run for which to store each ClientApp's runtime.
        runtime : float
            The runtime in seconds to add to the `run_id`'s cumulative total.
        """

    def _refresh_run_series_context(
        self,
        run_id: int,
        series_id: int,
    ) -> None:
        """Initialize or refresh the Context for a run series."""
        context = create_run_context(run_id, series_id)
        if existing_context := self.get_run_series_context(series_id):
            context.state = existing_context.state
        self.set_run_series_context(series_id=series_id, context=context)
