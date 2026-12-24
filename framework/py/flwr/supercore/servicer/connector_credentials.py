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
"""Load server-side OAuth credentials for authorized connector operations."""

from flwr.supercore.corestate import CoreState
from flwr.supercore.error import ApiErrorCode, FlowerError
from flwr.supercore.task_process.connector import registry as connector_registry
from flwr.supercore.task_process.connector.oauth import OAuthFlow
from flwr.supercore.typing import ConnectorRecord, JSONObject
from flwr.supercore.utils import strict_json_dumps, strict_json_loads_object


def load_connector_credentials(
    connector: ConnectorRecord, state: CoreState
) -> JSONObject:
    """Refresh a connection's token and omit its refresh token from callers."""
    credentials_json = connector.credentials_json
    try:
        credentials = strict_json_loads_object(credentials_json)
        if OAuthFlow.credentials_need_refresh(credentials):

            def refresh() -> str:
                """Refresh only if the stored snapshot has not changed."""
                flow = connector_registry.get_oauth_flow(connector.connector_ref)
                return strict_json_dumps(
                    flow.refresh_credentials(credentials), compact=True
                )

            stored_credentials = state.update_connector_credentials(
                connector.connector_id, credentials_json, refresh
            )
            if stored_credentials is None:
                raise ValueError("Connector no longer exists.")
            credentials = strict_json_loads_object(stored_credentials)
        credentials.pop("refresh_token", None)
        return credentials
    # OAuth errors can contain tokens; never expose their messages to API clients.
    except Exception:  # pylint: disable=broad-exception-caught
        raise FlowerError(
            ApiErrorCode.CONNECTOR_FAILURE,
            "Connector credentials could not be refreshed.",
        ) from None
