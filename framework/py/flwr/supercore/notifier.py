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
"""Notification interface and no-op implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING
from uuid import UUID

from flwr.proto.control_pb2 import Notification  # pylint: disable=E0611

if TYPE_CHECKING:
    from flwr.supercore.corestate import CoreState


class Notifier(ABC):
    """Manage notifications for one CoreState instance.

    Parameters
    ----------
    state : CoreState
        Owning state. Database access starts after state initialization.
    """

    def __init__(self, state: CoreState) -> None:
        self.state = state

    @abstractmethod
    def create_notification(self, notification: Notification) -> Notification | None:
        """Persist producer content and assign its identity and creation time.

        Parameters
        ----------
        notification : Notification
            Content and recipient supplied by a trusted producer.

        Returns
        -------
        Notification | None
            The persisted notification, or None when notifications are disabled.
        """

    @abstractmethod
    def list_notifications(self, flwr_aid: str) -> list[Notification]:
        """Return a recipient's notifications, including archived items.

        Parameters
        ----------
        flwr_aid : str
            Recipient account ID resolved by the authenticated caller.

        Returns
        -------
        list[Notification]
            Owned notifications, newest first.
        """

    @abstractmethod
    def set_notification_state(
        self,
        flwr_aid: str,
        notification_id: UUID,
        *,
        read: bool | None = None,
        archived: bool | None = None,
    ) -> Notification:
        """Update only the recipient's supplied read and archive state.

        Parameters
        ----------
        flwr_aid : str
            Recipient account ID resolved by the authenticated caller.
        notification_id : UUID
            Notification to update.
        read : bool | None
            True marks read, False clears read_at, and None preserves it.
        archived : bool | None
            True archives, False clears archived_at, and None preserves it.

        Returns
        -------
        Notification
            The owned notification with its updated state.

        Raises
        ------
        LookupError
            The notification does not exist or belongs to another account.
        """


class NoOpNotifier(Notifier):
    """Disable notification persistence."""

    def create_notification(self, notification: Notification) -> Notification | None:
        """Leave producer notifications unpersisted."""
        return None

    def list_notifications(self, flwr_aid: str) -> list[Notification]:
        """Return an empty inbox."""
        return []

    def set_notification_state(
        self,
        flwr_aid: str,
        notification_id: UUID,
        *,
        read: bool | None = None,
        archived: bool | None = None,
    ) -> Notification:
        """Treat every notification as unavailable."""
        raise LookupError("Notification not found")
