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
"""NoOp implementation of FederationManager."""


from typing import cast

from flwr.common.constant import NOOP_ACCOUNT_NAME, NOOP_FLWR_AID
from flwr.proto.federation_config_pb2 import SimulationConfig  # pylint: disable=E0611
from flwr.proto.federation_pb2 import (  # pylint: disable=E0611
    Account,
    Invitation,
    Member,
)
from flwr.proto.space_pb2 import SpaceParticipant  # pylint: disable=E0611
from flwr.supercore.constant import (
    DEFAULT_SIMULATION_CONFIG,
    NOOP_FEDERATION_DESCRIPTION,
    NOOP_FEDERATION_ID,
    ActionType,
)
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.typing import ActionContext
from flwr.superlink.federation.typing import Federation

from .federation_manager import FederationManager


class UnsupportedError(FlowerError):
    """Exception raised when operation is unsupported by NoOpFederationManager."""

    def __init__(self, message: str):
        super().__init__(
            message=message,
            code=ApiErrorCode.NO_FEDERATION_MANAGEMENT_SUPPORT,
        )


# pylint: disable-next=too-many-public-methods
class NoOpFederationManager(FederationManager):
    """No-Op FederationManager implementation."""

    def __init__(self, simulation: bool = False) -> None:
        self._simulation = simulation
        self._simulation_config: SimulationConfig | None = None
        if self._simulation:
            self._simulation_config = SimulationConfig()
            self._simulation_config.CopyFrom(DEFAULT_SIMULATION_CONFIG)

    def exists(self, federation_id: str) -> bool:
        """Check if a federation exists."""
        return federation_id == NOOP_FEDERATION_ID

    def has_member(self, flwr_aid: str, federation_id: str) -> bool:
        """Check if the given account is a member of the federation."""
        if not self.exists(federation_id):
            raise ValueError(f"Federation '{federation_id}' does not exist.")
        return flwr_aid == NOOP_FLWR_AID

    def get_run_space_ids(self, flwr_aid: str) -> list[str]:
        """Include participating Spaces without adding them to the deployment list."""
        return [space.id for space in self.linkstate.get_spaces(flwr_aid)]

    def can_access_run_space(self, flwr_aid: str, space_id: str) -> bool:
        """Apply the same participation rules to direct and paginated reads."""
        return space_id in self.get_run_space_ids(flwr_aid)

    def filter_nodes(self, node_ids: set[int], federation_id: str) -> set[int]:
        """Given a list of node IDs, return sublist with nodes in federation."""
        if not self.exists(federation_id):
            raise ValueError(f"Federation '{federation_id}' does not exist.")
        return node_ids

    def has_node(self, node_id: int, federation_id: str) -> bool:
        """Given a node ID, check if it is in the federation."""
        if not self.exists(federation_id):
            raise ValueError(f"Federation '{federation_id}' does not exist.")
        return True

    def ensure_default_space(self) -> None:
        """Create the OSS default Space on startup if missing."""
        # Agent Spaces can already exist when an older OSS database is upgraded.
        if NOOP_FEDERATION_ID not in self.get_run_space_ids(NOOP_FLWR_AID):
            self.linkstate.create_space(
                space_id=NOOP_FEDERATION_ID,
                participants=[SpaceParticipant(flwr_aid=NOOP_FLWR_AID)],
            )

    def ensure_default_federations_exist(self, flwr_aid: str) -> None:
        """Skip per-request provisioning because startup creates the OSS Space."""
        _ = flwr_aid

    def get_federations(self, flwr_aid: str) -> list[Federation]:
        """Get federations of which the account is a member."""
        if flwr_aid != NOOP_FLWR_AID:
            return []
        return [
            Federation(
                id=NOOP_FEDERATION_ID,
                description=NOOP_FEDERATION_DESCRIPTION,
                members=[
                    Member(
                        account=Account(id=NOOP_FLWR_AID, name=NOOP_ACCOUNT_NAME),
                        role="owner",
                    )
                ],
                nodes=[],
                runs=[],
                archived=False,
                simulation=self._simulation,
                config=self._simulation_config,
                can_invite_members=False,
                can_add_supernodes=False,
                member_count=1,
            )
        ]

    def get_details(self, federation_id: str) -> Federation:
        """Get details of the federation."""
        if federation_id != NOOP_FEDERATION_ID:
            raise ValueError(f"Federation '{federation_id}' does not exist.")

        # Only include Runs belonging to this deployment.
        runs = list(self.linkstate.get_run(space_ids=[federation_id]))
        nodes = list(self.linkstate.get_node_info(owner_aids=[NOOP_FLWR_AID]))
        only_account = Account(id=NOOP_FLWR_AID, name=NOOP_ACCOUNT_NAME)
        return Federation(
            id=NOOP_FEDERATION_ID,
            description=NOOP_FEDERATION_DESCRIPTION,
            members=[
                Member(account=only_account, role="owner"),
            ],
            nodes=nodes,
            runs=runs,
            archived=False,
            simulation=self._simulation,
            config=self._simulation_config,
            can_invite_members=False,
            can_add_supernodes=False,
            member_count=1,
        )

    def get_simulation_config(self, federation_id: str) -> SimulationConfig | None:
        """Get the simulation configuration."""
        if federation_id != NOOP_FEDERATION_ID:
            raise FlowerError(
                ApiErrorCode.FEDERATION_NOT_FOUND_OR_NO_PERMISSION,
                "Simulation configuration unavailable for federation "
                f"'{federation_id}'.",
            ) from None

        if not self._simulation:
            return None

        config = SimulationConfig()
        config.CopyFrom(cast(SimulationConfig, self._simulation_config))
        return config

    def set_simulation_config(
        self, flwr_aid: str, federation_id: str, config: SimulationConfig
    ) -> None:
        """Set the simulation configuration."""
        _ = flwr_aid
        if federation_id != NOOP_FEDERATION_ID or not self._simulation:
            raise FlowerError(
                ApiErrorCode.FEDERATION_NOT_FOUND_OR_NO_PERMISSION,
                "Cannot set simulation configuration for federation "
                f"'{federation_id}'.",
            ) from None
        cast(SimulationConfig, self._simulation_config).MergeFrom(config)

    def set_icon_key(
        self, flwr_aid: str, federation_id: str, icon_key: str | None
    ) -> None:
        """Set or clear the custom icon for a federation."""
        raise UnsupportedError(
            "`set_icon_key` is not supported by NoOpFederationManager."
        )

    def create_federation(
        self,
        flwr_aid: str,
        federation_id: str,
        description: str,
        simulation: bool | None = None,
    ) -> Federation:
        """Create a new federation."""
        raise UnsupportedError(
            "`create_federation` is not supported by NoOpFederationManager."
        )

    def archive_federation(self, flwr_aid: str, federation_id: str) -> None:
        """Archive an existing federation."""
        raise UnsupportedError(
            "`archive_federation` is not supported by NoOpFederationManager."
        )

    def add_supernode(self, flwr_aid: str, federation_id: str, node_id: int) -> None:
        """Add a SuperNode to a federation."""
        raise UnsupportedError(
            "`add_supernode` is not supported by NoOpFederationManager."
        )

    def remove_supernode(self, flwr_aid: str, federation_id: str, node_id: int) -> None:
        """Remove a SuperNode from a federation."""
        raise UnsupportedError(
            "`remove_supernode` is not supported by NoOpFederationManager."
        )

    def remove_account(
        self, flwr_aid: str, federation_id: str, target_account_name: str | None
    ) -> str:
        """Remove an account from a federation."""
        raise UnsupportedError(
            "`remove_account` is not supported by NoOpFederationManager."
        )

    def create_invitation(
        self, flwr_aid: str, federation_id: str, invitee_account_name: str
    ) -> None:
        """Create an invitation for an account to join a federation."""
        raise UnsupportedError(
            "`create_invitation` is not supported by NoOpFederationManager."
        )

    def list_invitations(
        self, flwr_aid: str
    ) -> tuple[list[Invitation], list[Invitation]]:
        """List invitations visible to the given account."""
        raise UnsupportedError(
            "`list_invitations` is not supported by NoOpFederationManager."
        )

    def accept_invitation(self, flwr_aid: str, federation_id: str) -> None:
        """Accept a pending invitation to join a federation."""
        raise UnsupportedError(
            "`accept_invitation` is not supported by NoOpFederationManager."
        )

    def reject_invitation(self, flwr_aid: str, federation_id: str) -> None:
        """Reject a pending invitation to join a federation."""
        raise UnsupportedError(
            "`reject_invitation` is not supported by NoOpFederationManager."
        )

    def revoke_invitation(
        self, flwr_aid: str, federation_id: str, invitee_account_name: str
    ) -> None:
        """Revoke a pending invitation."""
        raise UnsupportedError(
            "`revoke_invitation` is not supported by NoOpFederationManager."
        )

    def report_run_usage(self) -> None:
        """Call hook to report usage for runs.

        This method is called on successful run status transition to FINISHED and when
        runs are marked as failed due to expired tokens.
        """

    def can_execute(
        self, flwr_aid: str, action: ActionType, context: ActionContext
    ) -> None:
        """Check if an account can execute an action under a given context."""
        _ = (flwr_aid, action, context)
