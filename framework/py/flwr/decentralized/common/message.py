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
"""Messages exchanged between decentralized nodes."""

from dataclasses import dataclass
from typing import Any

from flwr.app.message import Message

from .typing import Action


@dataclass(frozen=True)
class AggregateRequest:
    """Message exchanged between decentralized nodes for aggregation.

    Attributes
    ----------
    action : Action
        Action to be performed by decentralized nodes.
    source_node_id : str
        ID of the source node sending the message.
    round_number : int
        Current round number of the decentralized training process.
    msg : Message | None
        Message holding the arrays being exchanged, if any.
    exchange_id : str | None
        ID of the PUSHPULL exchange. Replies (PUSH or CANCEL) echo the ID of the request
        they answer, so that late replies are not matched to a newer exchange.
    completed_exchange_id : str | None
        ID of the exchange that the sender of a reply had itself started with the
        receiver, if both contacted each other. The reply completes both exchanges, so
        the receiver must ignore the request of that one if it arrives later.
    """

    action: Action
    source_node_id: str
    round_number: int
    msg: Message | None = None
    exchange_id: str | None = None
    completed_exchange_id: str | None = None

    def to_kwargs(self) -> dict[str, Any]:
        """Convert message to kwargs for easier handling."""
        return {
            "action": self.action,
            "source_node_id": self.source_node_id,
            "round_number": self.round_number,
            "msg": self.msg,
            "exchange_id": self.exchange_id,
            "completed_exchange_id": self.completed_exchange_id,
        }
