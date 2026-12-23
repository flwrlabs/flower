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
"""Utility functions for CoreState."""


import re
from datetime import UTC, datetime
from os import urandom

from flwr.app import Context, Message
from flwr.app.metadata import Metadata
from flwr.common import serde
from flwr.proto.message_pb2 import Context as ProtoContext  # pylint: disable=E0611
from flwr.supercore.constant import (
    SPACE_ID_PATTERN,
    SPACE_SLUG_PATTERN,
    SPACE_SLUG_REQUIREMENTS,
)
from flwr.supercore.date import now
from flwr.supercore.utils import strict_json_loads

# unix timestamp of 28 February 2025 00h:00m:00s UTC
_MIN_VALID_MESSAGE_CREATED_AT = 1740700800.0


def canonical_space_id(space_id: str) -> str:
    """Lowercase only the ASCII slug and preserve the namespace as supplied."""
    namespace, separator, slug = space_id.partition("/")
    # Unicode lowercasing can turn invalid input such as K into an ASCII ID.
    if not slug.isascii():
        return space_id
    return f"{namespace}{separator}{slug.lower()}"


def validate_space_slug(slug: str) -> None:
    """Validate a standalone Space slug before the namespace is known."""
    if not re.fullmatch(SPACE_SLUG_PATTERN, slug):
        raise ValueError(f"A Space slug must contain {SPACE_SLUG_REQUIREMENTS}.")


def validate_space_id(space_id: str) -> None:
    """Check caller-supplied Space IDs before storing them."""
    if not re.fullmatch(SPACE_ID_PATTERN, space_id):
        raise ValueError(
            "Expected @owner/slug. The namespace may contain only ASCII letters, "
            "digits, hyphens, or underscores. "
            f"The slug must contain {SPACE_SLUG_REQUIREMENTS}."
        )


def validate_event_cursor(after_seq: int, head: int, limit: int) -> None:
    """Reject cursors outside the committed feed and invalid page sizes."""
    if not 0 <= after_seq <= head:
        raise ValueError("after_seq must be between zero and the feed head")
    if limit <= 0:
        raise ValueError("limit must be positive")


def generate_rand_int_from_bytes(
    num_bytes: int, exclude: set[int] | None = None
) -> int:
    """Generate a random unsigned integer from `num_bytes` bytes.

    If `exclude` is set, this function guarantees such number is not returned.
    """
    num = int.from_bytes(urandom(num_bytes), "little", signed=False)

    if exclude:
        while num in exclude:
            num = int.from_bytes(urandom(num_bytes), "little", signed=False)
    return num


def timestamp_to_iso(value: datetime | str | None) -> str:
    """Return a timestamp row value as an ISO-formatted string.

    A TIMESTAMP column in the database can be represented as a `datetime` object or an
    ISO-formatted string. This function ensures that the returned value is always
    an ISO-formatted string. If the input value is None, return an empty string.
    """
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat()
    try:
        return datetime.fromisoformat(value).isoformat()
    except ValueError:
        return value


def context_to_bytes(context: Context) -> bytes:
    """Serialize `Context` to bytes."""
    return serde.context_to_proto(context).SerializeToString()


def context_from_bytes(context_bytes: bytes) -> Context:
    """Deserialize `Context` from bytes."""
    return serde.context_from_proto(ProtoContext.FromString(context_bytes))


def validate_task_event_data(data: str) -> None:
    """Validate that task event data is a JSON object string."""
    payload = strict_json_loads(data)
    if not isinstance(payload, dict):
        raise ValueError("Task event data must be a JSON object.")


def validate_message_metadata(metadata: Metadata) -> list[str]:
    """Validate destination-addressed Message metadata independently of its body."""
    errors = []
    if not metadata.message_id:
        errors.append("empty `metadata.message_id`")
    if metadata.created_at < _MIN_VALID_MESSAGE_CREATED_AT:
        errors.append("`metadata.created_at` must be a valid Unix timestamp")
    if metadata.ttl <= 0:
        errors.append("`metadata.ttl` must be higher than zero")
    try:
        datetime.fromtimestamp(metadata.created_at + metadata.ttl, tz=UTC)
    except (OverflowError, ValueError, OSError):
        errors.append("Message expiration is outside the supported timestamp range")
    if metadata.created_at + metadata.ttl <= now().timestamp():
        errors.append("Message TTL has expired")
    return errors


def validate_task_message(
    message: Message, node_id: int
) -> list[str]:  # pylint: disable=R0912
    """Validate a task Message."""
    validation_errors = []
    metadata = message.metadata

    if metadata.message_id == "":
        validation_errors.append("empty `metadata.message_id`")

    if metadata.run_id == 0:
        validation_errors.append("`metadata.run_id` is not set.")

    if metadata.src_task_id is None:
        validation_errors.append("`metadata.src_task_id` is not set.")

    if metadata.dst_task_id is None:
        validation_errors.append("`metadata.dst_task_id` is not set.")

    if metadata.src_task_id == metadata.dst_task_id:
        validation_errors.append(
            "`metadata.src_task_id` and `metadata.dst_task_id` must be different."
        )

    if metadata.src_node_id != node_id:
        validation_errors.append(
            f"`metadata.src_node_id` does not match CoreState node ID {node_id}"
        )

    if metadata.dst_node_id != node_id:
        validation_errors.append(
            f"`metadata.dst_node_id` does not match CoreState node ID {node_id}"
        )

    if metadata.created_at < _MIN_VALID_MESSAGE_CREATED_AT:
        validation_errors.append(
            "`metadata.created_at` must be a float that records the unix timestamp "
            "in seconds when the message was created."
        )

    if metadata.ttl <= 0:
        validation_errors.append("`metadata.ttl` must be higher than zero")
    elif metadata.created_at + metadata.ttl <= now().timestamp():
        validation_errors.append("Message TTL has expired")

    if metadata.message_type == "":
        validation_errors.append("`metadata.message_type` MUST be set")

    if message.has_content() == message.has_error():
        validation_errors.append(
            "Either message `content` or `error` MUST be set (but not both)"
        )

    return validation_errors
