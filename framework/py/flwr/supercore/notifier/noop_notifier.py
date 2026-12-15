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
"""No-op notification implementation."""

from collections.abc import Sequence
from uuid import UUID

from flwr.proto.control_pb2 import (  # pylint: disable=E0611
    GetNotificationPreferencesResponse,
    Notification,
    NotificationPreferences,
)
from flwr.proto.task_pb2 import Task  # pylint: disable=E0611
from flwr.supercore.error import ApiErrorCode, FlowerError

from .notifier import Notifier


class NoOpNotifier(Notifier):
    """Disable notification persistence."""

    def on_task_finished(self, task: Task) -> None:
        """Leave task completion notifications disabled."""

    def create_notification(self, notification: Notification) -> None:
        """Leave producer notifications unpersisted."""

    def list_notifications(self, flwr_aid: str) -> list[Notification]:
        """Return an empty inbox."""
        return []

    def get_notification_preferences(
        self, flwr_aid: str
    ) -> GetNotificationPreferencesResponse:
        """Expose no configurable activities when notifications are disabled."""
        return GetNotificationPreferencesResponse()

    def set_notification_preferences(
        self, flwr_aid: str, preferences: Sequence[NotificationPreferences]
    ) -> None:
        """Ignore empty batches and reject settings for unavailable activities."""
        if not preferences:
            return
        raise FlowerError(
            ApiErrorCode.INVALID_NOTIFICATION_REQUEST, "Notifications are not enabled"
        )

    def set_notification_state(
        self,
        flwr_aid: str,
        notification_id: UUID,
        *,
        read: bool | None = None,
        archived: bool | None = None,
    ) -> Notification:
        """Treat every notification as unavailable."""
        raise FlowerError(ApiErrorCode.NOTIFICATION_NOT_FOUND, "Notification not found")
