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
"""Flower error translation for protobuf-over-HTTP clients."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

from flwr.supercore.error import FlowerError

if TYPE_CHECKING:
    from flwr.supercore.protobuf.client import ProtobufCall, ProtobufRequestContext


class FlowerErrorHttpInterceptor:
    """Raise structured HTTP errors as FlowerError instances.

    Protobuf clients install this by default and retain the HTTP status error
    as the cause for callers that apply transport policies.
    """

    def intercept(
        self,
        context: ProtobufRequestContext,
        call_next: ProtobufCall,
    ) -> httpx.Response:
        """Restore Flower errors while preserving other HTTP exceptions."""
        try:
            response = call_next(context)
            if response.is_error:
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            try:
                error = FlowerError.from_json(exc.response.text)
            except httpx.ResponseNotRead:
                # An inner interceptor rejected the stream before its caller owned it.
                exc.response.close()
                error = None
            if error is not None:
                raise error from exc
            raise
        return response
