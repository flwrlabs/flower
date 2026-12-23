# Copyright 2026 Inria (cyrille kenfack & davide frey). All Rights Reserved.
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
"""Shared types and defaults for decentralized nodes."""

from enum import Enum

DEFAULT_IP_ADDRESS = "0.0.0.0"
DEFAULT_PORT = 0


class Mode(Enum):
    """Mode to be performed by decentralized nodes in the communication."""

    PUSHPULL = "PUSHPULL"
    PUSH = "PUSH"


class Action(Enum):
    """Action to be performed by decentralized nodes."""

    PUSHPULL = "PUSHPULL"
    PUSH = "PUSH"
    CANCEL = "CANCEL"
