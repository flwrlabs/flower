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
"""Constants for protobuf-over-HTTP APIs."""


PROTOBUF_MEDIA_TYPE = "application/protobuf"
PROTOBUF_STREAM_MEDIA_TYPE = "application/flower-protobuf-stream"
# Older servers reject this type before creating a federation in the wrong namespace.
CREATE_FEDERATION_NAMESPACE_MEDIA_TYPE = (
    "application/flower-federation-namespace-protobuf"
)
FRAME_HEADER_SIZE = 4
