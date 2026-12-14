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
"""Notification interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from uuid import UUID

from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    GetNotificationPreferencesResponse,
    Notification,
    NotificationPreferences,
)
from flwr.proto.task_pb2 import Task  # pylint: disable=E0611


class Notifier(ABC):
    """Manage notification creation and recipient inbox state."""

    @abstractmethod
    def on_task_finished(self, task: Task) -> None:
        """Handle a successful terminal task transition.

        SQL-backed state calls this within the transition's transaction.

        Parameters
        ----------
        task : Task
            Snapshot of the task that reached its terminal state.
        """

    @abstractmethod
    def create_notification(self, notification: Notification) -> None:
        """Persist producer content when notifications are enabled.

        Parameters
        ----------
        notification : Notification
            Content and recipient supplied by a trusted producer.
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

    def get_notification_catalog(self) -> GetNotificationPreferencesResponse:
        """Return ordered read-only metadata, empty for notifiers without a catalogue.

        Returns
        -------
        GetNotificationPreferencesResponse
            Groups and channel labels without recipient preference values.
        """
        # Existing notifiers keep their preference API until they provide settings copy.
        return GetNotificationPreferencesResponse()

    @abstractmethod
    def get_notification_preferences(
        self, flwr_aid: str
    ) -> list[NotificationPreferences]:
        """Return the recipient's resolved activity and channel preferences.

        Parameters
        ----------
        flwr_aid : str
            Account ID resolved by the authenticated caller.

        Returns
        -------
        list[NotificationPreferences]
            Supported activities and their effective channel settings.
        """

    @abstractmethod
    def set_notification_preferences(
        self, flwr_aid: str, preferences: Sequence[NotificationPreferences]
    ) -> None:
        """Atomically update the recipient's supplied activity/channel settings.

        Parameters
        ----------
        flwr_aid : str
            Account ID resolved by the authenticated caller.
        preferences : Sequence[NotificationPreferences]
            Distinct supported activities and their explicit channel choices.
            Omitted activities and channels retain their settings.

        Raises
        ------
        FlowerError
            An activity is repeated or an activity/channel is unsupported.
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
        FlowerError
            The notification does not exist or belongs to another account.
        """
