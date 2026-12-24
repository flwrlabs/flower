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
"""Base error types for API-facing error translation."""


from __future__ import annotations

import json
from enum import IntEnum


class FlowerError(Exception):
    """Base exception for API errors exposed through client-safe responses.

    Parameters
    ----------
    code : int
        Internal numeric error code used to look up the API error contract.
    message : str
        Sensitive diagnostic message intended for server-side logs.
    public_details : str | None
        Optional client-safe details to include in the serialized error payload.
    """

    def __init__(
        self,
        code: int,
        message: str,
        public_details: str | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message  # Sensitive message
        self.public_details = public_details

    def to_json(self, public_message: str) -> dict[str, int | str]:
        """Return the client-visible HTTP error payload as a JSON dictionary.

        Parameters
        ----------
        public_message : str
            Sanitized message that should be exposed to the client instead of the
            internal diagnostic message.

        Returns
        -------
        dict[str, int | str]
            A JSON dictionary containing the error code and client-visible detail,
            plus any client-safe extra information attached to the error.
        """
        payload: dict[str, int | str] = {
            "code": self.code,
            "detail": public_message,
        }
        if self.public_details is not None:
            payload["extra"] = self.public_details
        return payload

    @staticmethod
    def from_json(value: str | None) -> FlowerError | None:
        """Deserialize a client-visible HTTP error payload.

        The internal diagnostic message is not transmitted over the wire. The returned
        error therefore uses the public ``detail`` as its ``message`` value.
        """
        if value is None:
            return None

        try:
            payload = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return None

        if not isinstance(payload, dict):
            return None

        code = payload.get("code")
        public_message = payload.get("detail")
        public_details = payload.get("extra")

        if (
            not isinstance(code, int)
            or isinstance(code, bool)
            or not isinstance(public_message, str)
        ):
            return None
        if public_details is not None and not isinstance(public_details, str):
            return None

        return FlowerError(
            code=code,
            message=public_message,
            public_details=public_details,
        )


class ApiErrorCode(IntEnum):
    """API error code."""

    # Control API errors (1-1000)
    NO_FEDERATION_MANAGEMENT_SUPPORT = 1
    FEDERATION_NOT_FOUND_OR_NO_PERMISSION = 2
    ACCOUNT_ALREADY_MEMBER = 3
    FEDERATION_ALREADY_EXISTS = 4
    INVITE_ALREADY_EXISTS = 5
    ACCOUNTS_NOT_FOUND = 6
    FEDERATION_NOT_FOUND_OR_NO_PENDING_INVITE = 7
    ACCOUNT_NOT_A_MEMBER = 8
    NO_PERMISSIONS = 9
    FORBIDDEN_ACTION = 10
    SUPERNODE_ALREADY_IN_FEDERATION = 11
    FEDERATION_NOT_SPECIFIED = 12
    ENTITLEMENT_ERROR = 13
    FAILED_TO_CREATE_RUN = 14
    INVALID_RUN_CONFIG = 15
    RUN_ID_NOT_FOUND = 16
    RUN_SERIES_ID_NOT_FOUND = 17
    RUN_ALREADY_FINISHED = 18
    NO_ACCOUNT_AUTH = 19
    NO_ARTIFACT_PROVIDER = 20
    PULL_UNFINISHED_RUN = 21
    PUBLIC_KEY_NOT_VALID = 22
    PUBLIC_KEY_ALREADY_IN_USE = 23
    NODE_NOT_FOUND = 24
    FEDERATION_NOT_FOUND = 25
    FEDERATION_NOT_FOUND_OR_NOT_MEMBER = 26
    INVALID_FEDERATION_NAME = 27
    NODE_NOT_FOUND_OR_NOT_OWNER = 28
    ACCOUNT_INFO_NOT_FOUND = 29
    RUN_NOT_ASSOCIATED_WITH_ACCOUNT = 30
    RUN_ID_NOT_BELONG_TO_ACCOUNT = 31
    UNSUPPORTED_FAB_HUB_TRANSPORT = 32
    INVALID_APP_SPEC = 33
    FAB_DOWNLOAD_LINK_FAILURE = 34
    FAB_DOWNLOAD_FAILURE = 35
    ACCOUNT_AUTHENTICATION_FAILED = 36
    ACCOUNT_AUTHENTICATION_NOT_INITIALIZED = 37
    INVALID_CONNECTOR_REQUEST = 38
    CONNECTOR_NOT_FOUND = 39
    CONNECTOR_FAILURE = 40
    LICENSE_CHECK_FAILED = 41
    INVALID_AUTOMATION_REQUEST = 42
    INVALID_RUN_SERIES_DESCRIPTION = 43
    AGENTAPP_USER_PROMPT_REQUIRED = 44
    INVALID_SUPERNODE_LOCATION = 45
    INVALID_AGENT_REQUEST = 46
    INVALID_SPACE_REQUEST = 47
    SPACE_NOT_FOUND = 48
    INVALID_USER_EVENT_CURSOR = 49
    AGENT_CONFIG_VERSION_CONFLICT = 50
    AGENT_NOT_FOUND = 51
    NOTIFICATION_NOT_FOUND = 52
    INVALID_NOTIFICATION_REQUEST = 53

    # Common API errors (1001-2000)
    RUNTIME_VERSION_INCOMPATIBLE = 1001
    UNSUPPORTED_CONTENT_TYPE = 1002
    INVALID_PROTOBUF_PAYLOAD = 1003
    INVALID_HANDLER_RESPONSE = 1004
    LINKSTATE_NOT_INITIALIZED = 1005
    INVALID_PROTOBUF_REQUEST = 1006
    INVALID_PROTOBUF_RESPONSE = 1007
    RUNTIME_AUTHENTICATION_FAILED = 1008
    NODESTATE_NOT_INITIALIZED = 1009
    FLEET_API_TYPE_NOT_INITIALIZED = 1010
    SPACE_ITEMS_NOT_AVAILABLE = 1011

    # Fleet API errors (2001-3000)
    FLEET_SUPERNODE_REGISTRATION_DISABLED = 2001
    FLEET_SUPERNODE_UNREGISTRATION_DISABLED = 2002
    FLEET_INVALID_HEARTBEAT_INTERVAL = 2003
    FLEET_NODE_ACTIVATION_FAILED = 2004
    FLEET_NODE_DEACTIVATION_FAILED = 2005
    FLEET_NODE_UNREGISTRATION_FAILED = 2006
    FLEET_RUN_STATUS_NOT_ALLOWED = 2007
    FLEET_GET_RUN_FAILED = 2008
    FLEET_GET_FAB_FAILED = 2009
    # FLEET_OBJECT_CONTENT_INVALID = 2010 --- DELETED ---
    FLEET_MESSAGE_SOURCE_NODE_ID_MISMATCH = 2011

    # Runtime API errors (3001-4000)
    RUNTIME_CONNECTOR_CREDENTIALS_NOT_AVAILABLE = 3001
    RUNTIME_TASK_START_FAILED = 3002
    RUNTIME_AUTOMATION_CREATION_NOT_ALLOWED = 3003
    RUNTIME_UNEXPECTED_NODE_ID = 3004
    RUNTIME_ENDPOINT_UNAVAILABLE = 3005
    RUNTIME_TASK_CREATION_FAILED = 3006
    RUNTIME_TASK_CREATION_NOT_ALLOWED = 3007
    RUNTIME_INVALID_TASK_CREATION_REQUEST = 3008
    RUNTIME_INVALID_TASK_MESSAGE = 3009
    RUNTIME_CONNECTOR_NOT_AVAILABLE = 3010
    RUNTIME_RUN_SERIES_CONTEXT_NOT_FOUND = 3011
    RUNTIME_FAB_NOT_FOUND = 3012
    RUNTIME_INVALID_MESSAGE_COUNT = 3013
    RUNTIME_MESSAGE_RUN_ID_MISMATCH = 3014
    RUNTIME_INVALID_COMPACTED_CONTEXT_REQUEST = 3015
    RUNTIME_COMPACTED_CONTEXT_ALREADY_EXISTS = 3016
    RUNTIME_FILE_REVISION_CONFLICT = 3017
    RUNTIME_INVALID_FILE_KEY = 3018
    RUNTIME_CONNECTOR_TOOL_NOT_ALLOWED = 3019
