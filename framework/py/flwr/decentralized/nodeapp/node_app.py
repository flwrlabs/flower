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
"""NodeApp API for decentralized applications.

`NodeApp` provides a decorator-based API similar to `ClientApp`/`ServerApp`:

>>> app = NodeApp(subject="trainer", run_config={"local-epochs": 1})
>>>
>>> @app.train()
... def train(message: str, run_config: dict) -> None:
...     _ = (message, run_config)
>>>
>>> @app.evaluate()
... def evaluate(message: str, run_config: dict) -> None:
...     _ = (message, run_config)

It also supports loading multiple app definitions from `pyproject.toml`.
"""

# pylint: disable=too-many-lines

from __future__ import annotations

import base64
import copy
import dataclasses
import importlib
import inspect
import json
import logging
import random
import time
import tomllib
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
from nodemanager.application._application import App

from flwr.app.message.array import Array
from flwr.app.message.arrayrecord import ArrayRecord
from flwr.app.message.configrecord import ConfigRecord
from flwr.app.message.context import Context
from flwr.app.message.message import Message, make_message
from flwr.app.message.metricrecord import MetricRecord
from flwr.app.message_type import MessageType
from flwr.app.metadata import Metadata
from flwr.app.user_config import UserConfig
from flwr.clientapp.mod.utils import make_ffn
from flwr.clientapp.typing import ClientAppCallable, Mod
from flwr.common import RecordDict
from flwr.common.constant import NUM_PARTITIONS_KEY, PARTITION_ID_KEY
from flwr.common.logger import log
from flwr.common.typing import NDArrays
from flwr.decentralized.common.message import AggregateRequest
from flwr.decentralized.common.run_config import DLRunConfig
from flwr.decentralized.common.typing import Action, Mode
from flwr.serverapp.strategy.fedavg import FedAvg
from flwr.supercore.date import now
from flwr.supercore.inflatable.inflatable_object import InflatableObject
from flwr.supercore.inflatable.inflatable_utils import inflate_object_from_contents

NodeFn = ClientAppCallable
LOGGER = logging.getLogger(__name__)

# Arguments passed by keyword to legacy callbacks that declare them
LEGACY_CALLBACK_ARGS = frozenset({"message", "node_id", "run_config", "subject", "app"})


class NodeApp(App):  # type: ignore[misc]
    """Decorator-based decentralized app built on top of nodemanager `App`.

    Parameters
    ----------
    subject : str
        Logical topic/application name. This value is used as `App.name`.
    elapsed_time : int, default=2
        Seconds between two periodic runs.
    timeout : int, default=30
        Seconds to wait for a message to be sent and for a peer to reply.
    train_config : ConfigRecord | None, default=None
        Configuration passed to the `train` callback.

    Notes
    -----
    - Use :meth:`train` and :meth:`evaluate` decorators to register handlers.
    - The callbacks run periodically; peer messages only update the local arrays.
    """

    # pylint: disable=too-many-instance-attributes
    # pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
    def __init__(
        self,
        subject: str,
        initial_arrays: ArrayRecord | None = None,
        data_config: ConfigRecord | None = None,
        strategy: FedAvg | None = None,
        run_config: DLRunConfig | dict[str, Any] | None = None,
        train_config: ConfigRecord | None = None,
        eval_config: ConfigRecord | None = None,
        mods: list[Mod] | None = None,
        elapsed_time: int = 2,
        id: str | None = None,  # pylint: disable=redefined-builtin
        node_name: str | None = None,
        timeout: int = 30,
    ) -> None:
        """Initialize a NodeApp instance.

        Parameters
        ----------
        subject : str
            Logical topic/application name. This value is used as `App.name`.
        initial_arrays : ArrayRecord | None, default=None
            Initial arrays for the NodeApp. Represents model parameters or
            other stateful arrays to be used in training/evaluation.
        data_config : ConfigRecord | None, default=None
            Data configuration for the NodeApp.
        strategy : FedAvg | None, default=None
            Strategy defining the record keys used in messages. Its aggregation is not
            used: peer arrays are always averaged with equal weights.
        run_config : DLRunConfig | Dict[str, Any] | None, default=None
            Run configuration for the NodeApp.
        train_config : Optional[ConfigRecord], default=None
            Training configuration for the NodeApp.
        eval_config : Optional[ConfigRecord], default=None
            Evaluation configuration for the NodeApp.
        mods : list[Mod] | None, default=None
            List of mods for the NodeApp.
        elapsed_time : int, default=2
            Seconds between two periodic runs.
        id : Optional[str], default=None
            ID for the NodeApp.
        node_name : Optional[str], default=None
            Node name for the NodeApp.
        timeout : int, default=30
            Seconds to wait for a message to be sent and for a peer to reply.
        """
        if isinstance(run_config, dict):
            dl_fields = {field.name for field in dataclasses.fields(DLRunConfig)}
            runtime_run_config = {
                key: value for key, value in run_config.items() if key in dl_fields
            }
            extra_train_config = {
                key: value for key, value in run_config.items() if key not in dl_fields
            }
            run_config = runtime_run_config
            if extra_train_config:
                base_train_config: dict[str, Any] = (
                    dict(train_config) if train_config is not None else {}
                )
                base_train_config.update(extra_train_config)
                train_config = ConfigRecord(base_train_config)

        self.data_config = data_config or ConfigRecord()
        if data_config is not None:
            self._validate_data_config()
        self.arrays = initial_arrays or ArrayRecord({})
        self.train_metrics: MetricRecord | None = None
        self.eval_metrics: MetricRecord | None = None

        run_config = self._parse_run_config(run_config)

        # Own generator: seeding the global one would affect user code and other apps
        self._rng = random.Random(run_config.seed)
        super().__init__(
            name=subject,
            elapsed_time=elapsed_time,
            cycles=run_config.get_cycles(),
            id=id,
        )

        self._mods: list[Mod] = mods if mods is not None else []
        self.subject = subject

        self.strategy: FedAvg = strategy or FedAvg()
        self.parameters: NDArrays | None = None

        self.run_config = run_config
        self.train_config: ConfigRecord = (
            ConfigRecord() if train_config is None else train_config
        )
        self.eval_config: ConfigRecord = (
            ConfigRecord() if eval_config is None else eval_config
        )
        # Functions returning the callback bound to an app (see `_build_callback`)
        self._train_fn: Callable[[NodeApp], NodeFn] | None = None
        self._evaluate_fn: Callable[[NodeApp], NodeFn] | None = None

        self.timeout = timeout
        self.node_name = node_name

        # Context state shared by all callbacks and persisted across rounds
        self.state: RecordDict = RecordDict()

        # Peers that owe us a PUSHPULL reply, mapped to the exchange ID and the time of
        # the request (see `_now`)
        self.waiting_for_reply_from: dict[str, tuple[str | None, float]] = {}
        # Time at which each request was first received or completed (see `_now`), by
        # source, action, and ID of the request
        self._handled_requests: dict[tuple[str, Action, str], float] = {}
        self.count_steps: int = 0
        self.current_round: int = 0

    def _validate_data_config(self) -> None:
        """Validate that data_config contains required keys."""
        if not self.data_config:
            raise ValueError("data_config must not be empty")
        if PARTITION_ID_KEY not in self.data_config:
            raise ValueError(f"data_config must include '{PARTITION_ID_KEY}' key")
        if NUM_PARTITIONS_KEY not in self.data_config:
            raise ValueError(f"data_config must include '{NUM_PARTITIONS_KEY}' key")

    def set_data_config(self, override: ConfigRecord | dict[str, Any]) -> None:
        """Override data_config with provided config (merge on top of existing).

        Parameters
        ----------
        override : ConfigRecord | Dict[str, Any]
            Configuration dict containing at minimum PARTITION_ID_KEY and
            NUM_PARTITIONS_KEY.
            Will be merged into self.data_config.
        """
        if isinstance(override, dict):
            override = ConfigRecord(override)
        self.data_config.update(override)
        self._validate_data_config()
        self._rng.seed(
            self.run_config.seed + cast(int, self.data_config[PARTITION_ID_KEY])
        )

    def for_node(self, partition_id: int, num_partitions: int) -> NodeApp:
        """Return a deep copy of this NodeApp configured for a specific node.

        Parameters
        ----------
        partition_id : int
            Zero-based index of the virtual node this instance will represent.
        num_partitions : int
            Total number of virtual nodes in the simulation.

        Returns
        -------
        NodeApp
            A fully independent copy with ``data_config`` populated for the
            requested partition.
        """
        clone: NodeApp = copy.deepcopy(self)
        clone.set_data_config(
            {
                PARTITION_ID_KEY: partition_id,
                NUM_PARTITIONS_KEY: num_partitions,
            }
        )
        return clone

    def train(self, *, mods: list[Mod] | None = None) -> Callable[[NodeFn], NodeFn]:
        """Register the function handling `train` events.

        Parameters
        ----------
        mods : list[Mod] | None, optional
            List of mods to apply to the train function, by default None.

        Returns
        -------
        Callable[[NodeFn], NodeFn]
            A decorator registering the provided function.
        """

        def decorator(func: NodeFn) -> NodeFn:
            self._train_fn = self._build_callback(func, self._mods + (mods or []))
            return func

        return decorator

    def evaluate(self, *, mods: list[Mod] | None = None) -> Callable[[NodeFn], NodeFn]:
        """Register the function handling `evaluate` events.

        Parameters
        ----------
        mods : list[Mod] | None, optional
            List of mods to apply to the evaluate function, by default None.

        Returns
        -------
        Callable[[NodeFn], NodeFn]
            A decorator registering the provided function.
        """

        def decorator(func: NodeFn) -> NodeFn:
            self._evaluate_fn = self._build_callback(func, self._mods + (mods or []))
            return func

        return decorator

    def create_message(
        self,
        message_type: str,
        config: ConfigRecord,
    ) -> Message:
        """Create a Flower `Message` for a NodeApp callback.

        Parameters
        ----------
        message_type : str
            Type of the message (e.g., "train" or "evaluate").
        config : ConfigRecord
            Configuration to include in the message content.

        Returns
        -------
        Message
            A Flower `Message` instance containing the provided configuration and
            current arrays.
        """
        record = RecordDict(
            {
                self.strategy.arrayrecord_key: self.arrays,
                self.strategy.configrecord_key: config,
            }
        )
        # Set metadata explicitly: `Message(...)` reads the run and node IDs from
        # `TaskIdentity`, which only exists in SuperLink/SuperNode task processes.
        metadata = Metadata(
            run_id=0,
            message_id="",
            src_node_id=0,
            dst_node_id=0,
            reply_to_message_id="",
            group_id=self.subject,
            created_at=now().timestamp(),
            ttl=self.timeout,
            message_type=message_type,
        )
        return make_message(metadata=metadata, content=record)

    def create_context(
        self,
        *,
        run_id: int = 0,
        state: RecordDict | None = None,
        run_config: ConfigRecord | None = None,
    ) -> Context:
        """Create a Flower `Context` for a NodeApp callback.

        Parameters
        ----------
        run_id : int, optional
            The run ID, by default 0.
        state : Optional[RecordDict], optional
            The state to include in the context. If None, the persistent state
            of this NodeApp is used.
        run_config : Optional[ConfigRecord], optional
            The run configuration to include in the context. If None, the training
            configuration is used.

        Returns
        -------
        Context
            A Flower `Context` instance containing the provided configuration and state.
        """
        resolved_node_config = cast(UserConfig, self.data_config)
        if self.id is not None:
            resolved_node_config["node-id"] = self.id

        return Context(
            run_id=run_id,
            node_id=0,
            node_config=resolved_node_config,
            state=self.state if state is None else state,
            run_config=dict(
                cast(
                    UserConfig,
                    self.train_config if run_config is None else run_config,
                )
            ),
        )

    @staticmethod
    def _parse_run_config(
        run_config: DLRunConfig | dict[str, Any] | None,
    ) -> DLRunConfig:
        """Parse a DLRunConfig from a dict or return it if already a DLRunConfig.

        Parameters
        ----------
        run_config : DLRunConfig | Dict[str, Any] | None
            The run configuration to parse. Can be a DLRunConfig instance, a dict
            containing DLRunConfig fields, or None.

        Returns
        -------
        DLRunConfig
            A parsed DLRunConfig instance.
        """
        if run_config is None:
            return DLRunConfig(rounds=1)

        if isinstance(run_config, DLRunConfig):
            return run_config

        parsed_run_config = dict(run_config)
        parsed_run_config.setdefault("rounds", 1)

        protocol = parsed_run_config.get("protocol")
        if isinstance(protocol, str):
            parsed_run_config["protocol"] = Mode(protocol.upper())

        allowed_fields = {field.name for field in dataclasses.fields(DLRunConfig)}
        filtered_run_config = {
            key: value
            for key, value in parsed_run_config.items()
            if key in allowed_fields
        }

        return DLRunConfig(**filtered_run_config)

    @staticmethod
    def create_aggregate_request(
        action: Action,
        source_node_id: str,
        round_number: int,
        msg: Message | None = None,
        exchange_id: str | None = None,
        completed_exchange_id: str | None = None,
    ) -> AggregateRequest:
        """Create an `AggregateRequest` for peer-to-peer communication.

        Parameters
        ----------
        action : Action
            The action to perform.
        source_node_id : str
            The ID of the source node.
        round_number : int
            The round number.
        msg : Message | None, optional
            The message to include, by default None.
        exchange_id : str | None, optional
            The ID of the PUSHPULL exchange, by default None.
        completed_exchange_id : str | None, optional
            The ID of the source node's own exchange that a reply also completes, by
            default None.

        Returns
        -------
        AggregateRequest
            The created aggregate request.
        """
        return AggregateRequest(
            action=action,
            source_node_id=source_node_id,
            round_number=round_number,
            msg=msg,
            exchange_id=exchange_id,
            completed_exchange_id=completed_exchange_id,
        )

    @staticmethod
    def _supports_message_context_signature(callback: NodeFn) -> bool:
        """Return whether `callback` looks like a ClientApp-style function.

        Its parameters may have any name. The second one distinguishes it from a legacy
        callback, which cannot require an argument unknown to the runtime.
        """
        try:
            signature = inspect.signature(callback)
        except (TypeError, ValueError):
            return False

        positional_params = [
            param
            for param in signature.parameters.values()
            if param.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]

        return (
            len(positional_params) >= 2
            and positional_params[1].name not in LEGACY_CALLBACK_ARGS
            and positional_params[1].default is inspect.Parameter.empty
        )

    @staticmethod
    def _build_callback(func: NodeFn, mods: list[Mod]) -> Callable[[NodeApp], NodeFn]:
        """Return a function that binds `func`, wrapped in `mods`, to a NodeApp.

        Binding is deferred until the callback is invoked, because `for_node` copies the
        app but not its functions: a callback bound at registration would keep referring
        to the prototype.
        """
        is_legacy = not NodeApp._supports_message_context_signature(func)

        def bind(app: NodeApp) -> NodeFn:
            # Adapt before wrapping, as mods call the next function with a context
            # pylint: disable-next=protected-access
            ffn = app._adapt_legacy_callback(func) if is_legacy else func
            return make_ffn(ffn, mods)

        return bind

    def _adapt_legacy_callback(self, callback: NodeFn) -> NodeFn:
        """Return a ClientApp-style function calling a legacy callback."""

        def adapted(message: Message, context: Context) -> Message:
            callback_kwargs = self._legacy_callback_kwargs(
                callback,
                message="",
                node_id=self.id,
                run_config=context.run_config,
                subject=self.subject,
                app=self,
            )
            result = cast(Callable[..., Any], callback)(**callback_kwargs)
            if isinstance(result, Message):
                return result

            # Not the incoming message: the callback may have replaced `app.arrays`
            return self.create_message(
                message_type=message.metadata.message_type,
                config=ConfigRecord(cast(dict[str, Any], context.run_config)),
            )

        return adapted

    @staticmethod
    def _legacy_callback_kwargs(  # pylint: disable=too-many-arguments
        callback: NodeFn,
        *,
        message: str,
        node_id: str | None,
        run_config: UserConfig,
        subject: str,
        app: NodeApp,
    ) -> dict[str, Any]:
        """Return only keyword arguments accepted by a legacy callback."""
        try:
            signature = inspect.signature(callback)
        except (TypeError, ValueError):
            return {
                "message": message,
                "node_id": node_id,
                "run_config": dict(run_config),
                "subject": subject,
                "app": app,
            }

        accepted_kwargs: dict[str, Any] = {}
        accepts_var_kwargs = any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in signature.parameters.values()
        )
        candidate_kwargs = {
            "message": message,
            "node_id": node_id,
            "run_config": dict(run_config),
            "subject": subject,
            "app": app,
        }

        if accepts_var_kwargs:
            return candidate_kwargs

        for name, value in candidate_kwargs.items():
            param = signature.parameters.get(name)
            if param is not None and param.kind != inspect.Parameter.POSITIONAL_ONLY:
                accepted_kwargs[name] = value

        return accepted_kwargs

    def _invoke_callback(
        self,
        build_callback: Callable[[NodeApp], NodeFn],
        *,
        message_type: str,
        config: ConfigRecord,
    ) -> Message:
        """Invoke a registered callback and keep the state it leaves in the context.

        Parameters
        ----------
        build_callback : Callable[[NodeApp], NodeFn]
            Function returning the callback to invoke (see `_build_callback`).
        message_type : str
            The type of the message passed to the callback.
        config : ConfigRecord
            The configuration included in both the message and the context.

        Returns
        -------
        Message
            The message returned by the callback, or a newly created message if a legacy
            callback does not return one.
        """
        message = self.create_message(message_type=message_type, config=config)
        context = self.create_context(run_config=config)
        reply = build_callback(self)(message, context)
        self.state = context.state
        return reply

    @staticmethod
    def aggregate_request_from_str(message: str) -> AggregateRequest:
        """Deserialize a JSON string into an :class:`AggregateRequest`.

        Parameters
        ----------
        message : str
            JSON-encoded string produced by :meth:`aggregate_request_to_str`.

        Returns
        -------
        AggregateRequest
            The reconstructed aggregate request.
        """
        data = json.loads(message)
        msg: Message | None = None
        if data.get("msg") is not None:
            object_contents = {k: base64.b64decode(v) for k, v in data["msg"].items()}
            msg = inflate_object_from_contents(  # type: ignore[assignment]
                data["msg_root_id"], object_contents
            )
        return AggregateRequest(
            action=Action(data["action"]),
            source_node_id=str(data["source_node_id"]),
            round_number=int(data["round_number"]),
            msg=msg,
            exchange_id=data["exchange_id"],
            completed_exchange_id=data["completed_exchange_id"],
        )

    @staticmethod
    def aggregate_request_to_str(msg: AggregateRequest) -> str:
        """Serialize an :class:`AggregateRequest` to a JSON string.

        Parameters
        ----------
        msg : AggregateRequest
            The aggregate request to serialize.

        Returns
        -------
        str
            JSON-encoded representation of *msg*.
        """
        payload: dict[str, Any] = {
            "action": msg.action.value,
            "source_node_id": msg.source_node_id,
            "round_number": msg.round_number,
            "exchange_id": msg.exchange_id,
            "completed_exchange_id": msg.completed_exchange_id,
            "msg": None,
            "msg_root_id": None,
        }
        if msg.msg is not None:
            all_contents = NodeApp._collect_deflated(msg.msg)
            payload["msg"] = {
                k: base64.b64encode(v).decode() for k, v in all_contents.items()
            }
            payload["msg_root_id"] = msg.msg.object_id
        return json.dumps(payload)

    @staticmethod
    def _collect_deflated(obj: InflatableObject) -> dict[str, bytes]:
        """Recursively collect deflated bytes for *obj* and all its descendants."""
        result: dict[str, bytes] = {obj.object_id: obj.deflate()}
        if obj.children:
            for child in obj.children.values():
                result.update(NodeApp._collect_deflated(child))
        return result

    def _is_supported_action(self, action: Action) -> bool:
        """Return whether the incoming action is compatible with protocol."""
        if self.run_config.protocol == Mode.PUSH:
            return action == Action.PUSH

        return action in {Action.PUSHPULL, Action.PUSH, Action.CANCEL}

    def _is_valid_round(self, request: AggregateRequest) -> bool:
        """Return whether the request carries a valid (positive) round number.

        Rounds are not required to be synchronized across nodes; any round
        number ≥ 1 is accepted.
        """
        if request.round_number < 1:
            log(
                logging.WARNING,
                "[NodeApp:%s] Ignoring request with invalid round %s from %s.",
                self.name,
                request.round_number,
                request.source_node_id,
            )
            return False

        return True

    def _now(self) -> float:
        """Return the current time in seconds, from an arbitrary origin.

        Time is derived from the number of steps, so that it follows the simulated clock
        in simulations. Without a pause between steps (`elapsed_time=0`), steps say
        nothing about time and the wall clock is used instead.
        """
        if self.elapsed_time == 0:
            return time.monotonic()
        return float(self.count_steps * self.elapsed_time)

    def _is_duplicate_request(self, request: AggregateRequest) -> bool:
        """Return whether request was already handled recently.

        CANCEL is never a duplicate: it carries no payload to tell two of them
        apart, and dropping one would leave this node waiting for a reply.
        """
        if request.action == Action.CANCEL:
            return False

        # Forget requests received more than two local rounds and `timeout` ago. Rounds
        # of the requests are not used: peers may lag behind or be ahead of this node.
        current_time = self._now()
        two_rounds = 2 * self.run_config.get_steps_per_round() * self.elapsed_time
        max_age = max(two_rounds, self.timeout)
        self._handled_requests = {
            key: received_at
            for key, received_at in self._handled_requests.items()
            if current_time - received_at <= max_age
        }

        # Without an exchange ID, identify the request by its round and payload
        msg_key = request.msg.object_id if request.msg is not None else ""
        request_id = request.exchange_id or f"{request.round_number}:{msg_key}"
        request_key = (request.source_node_id, request.action, request_id)
        if request_key in self._handled_requests:
            log(
                logging.INFO,
                "[NodeApp:%s] Ignoring duplicate %s request from %s for round %s.",
                self.name,
                request.action.value,
                request.source_node_id,
                request.round_number,
            )
            return True

        self._handled_requests[request_key] = current_time
        return False

    def handle_message(self, message: str, node_id: str | None = None) -> None:
        """Handle an `AggregateRequest` received from a peer.

        The request is validated, then dispatched to the handler of its action. Messages
        that are not valid aggregate requests are ignored.

        Parameters
        ----------
        message : str
            The raw message payload received by the NodeApp.
        node_id : Optional[str], optional
            The ID of the node that sent the message, if available. Unused.
        """
        parsed_aggregate_message: AggregateRequest | None = None
        try:
            parsed_aggregate_message = self.aggregate_request_from_str(message)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            LOGGER.debug(
                "Failed to parse message as AggregateRequest: %s. Error: %s",
                message,
                exc,
            )

        if parsed_aggregate_message is not None:
            msg = parsed_aggregate_message
            if not msg.source_node_id:
                log(
                    logging.WARNING,
                    "[NodeApp:%s] Ignoring request with empty source node id.",
                    self.name,
                )
                return

            if not self._is_supported_action(msg.action):
                log(
                    logging.WARNING,
                    "[NodeApp:%s] Ignoring unsupported action %s for protocol %s.",
                    self.name,
                    msg.action.value,
                    self.run_config.protocol.value,
                )
                return

            if not self._is_valid_round(msg) or self._is_duplicate_request(msg):
                return

            if self.run_config.protocol == Mode.PUSH:
                self._update_own_parameters(msg)
                return

            handlers = {
                Action.PUSHPULL: self._handle_pushpull_request,
                Action.PUSH: self._handle_push_request,
                Action.CANCEL: self._handle_cancel_request,
            }

            handler = handlers.get(msg.action)
            if handler is not None:
                handler(msg)
                return
            return

    def periodic_run(self, view: list[str], node_id: str | None = None) -> None:
        """Run the next step of the current round.

        This method is called by nodemanager every `elapsed_time` seconds. The first
        step of a round evaluates the previous round and trains (`_training_round`). The
        other steps may exchange arrays with peers in view (`_try_communication`).

        Parameters
        ----------
        view : list[str]
            List of peer node IDs currently in view for communication.
        node_id : Optional[str], optional
            The ID of this node, if available. Unused.
        """
        if self.node_name is None:
            self.node_name = self.id
        # Skip peers that still owe a reply. Filtering before expiry leaves one step
        # between a timeout and the next attempt, so that an unresponsive peer cannot
        # keep this node busy and make it cancel every incoming exchange.
        available_peers = [
            peer_id for peer_id in view if peer_id not in self.waiting_for_reply_from
        ]
        self._expire_pending_replies()
        round_num = self.count_steps // self.run_config.get_steps_per_round() + 1
        step_in_round = self.count_steps % self.run_config.get_steps_per_round()

        if step_in_round == 0:
            self.current_round = round_num
            self._training_round(self.current_round)
        else:
            self._try_communication(
                view=available_peers,
                round_num=self.current_round,
                step_in_round=step_in_round,
            )

        self.count_steps += 1

    def _expire_pending_replies(self) -> None:
        """Stop waiting for peers that did not reply within `timeout` seconds."""
        current_time = self._now()
        # Expiry is only checked once per step, so wait for at least one full step
        max_age = max(self.timeout, self.elapsed_time)
        self.waiting_for_reply_from = {
            peer_id: (exchange_id, sent_at)
            for peer_id, (exchange_id, sent_at) in self.waiting_for_reply_from.items()
            if current_time - sent_at <= max_age
        }

    def _training_round(self, round_num: int) -> None:
        """Evaluate the previous round, then train unless all rounds are done."""
        # Without aggregation steps, the app keeps running after the final evaluation
        if round_num > self.run_config.rounds + 1:
            return

        if round_num > 1:
            round_i = round_num - 1
            if self._evaluate_fn is not None:
                log(
                    logging.INFO,
                    "[NodeApp:%s] Starting evaluation for round %s",
                    self.name,
                    round_i,
                )
                # An error must not prevent the next training round from running
                try:
                    msg = self._invoke_callback(
                        self._evaluate_fn,
                        message_type=MessageType.EVALUATE,
                        config=self.eval_config,
                    )

                    self.eval_metrics = cast(
                        MetricRecord, msg.content.get("metrics", MetricRecord())
                    )
                    log(
                        logging.INFO,
                        "[NodeApp:%s] Completed evaluation for round %s with "
                        "metrics: %s",
                        self.name,
                        round_i,
                        self.eval_metrics,
                    )
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    log(
                        logging.ERROR,
                        "[NodeApp:%s] Error during evaluation of round %s: %s",
                        self.name,
                        round_i,
                        exc,
                    )
        if round_num > self.run_config.rounds:
            # No further periodic run will expire pending replies
            self.waiting_for_reply_from.clear()
            log(
                logging.INFO,
                "[NodeApp:%s] Reached max rounds (%s). Stopping training.",
                self.name,
                self.run_config.rounds,
            )
            return

        try:
            if self._train_fn is not None:
                msg = self._invoke_callback(
                    self._train_fn,
                    message_type=MessageType.TRAIN,
                    config=self.train_config,
                )
                self._store_arrays_from_message(msg)
                self.train_metrics = cast(
                    MetricRecord, msg.content.get("metrics", MetricRecord())
                )
                log(
                    logging.INFO,
                    "[NodeApp:%s] Completed training round %s with metrics: %s",
                    self.name,
                    round_num,
                    self.train_metrics,
                )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            log(
                logging.ERROR,
                "[NodeApp:%s] Error during training round %s: %s",
                self.name,
                round_num,
                exc,
            )

    def _try_communication(
        self, view: list[str], round_num: int, step_in_round: int
    ) -> None:
        """Send the local arrays to randomly selected peers of `view`.

        With probability `communication_probability`, up to `n_nodes_to_share` peers
        are contacted. PUSH is one-way. PUSHPULL expects a reply: `_send_request`
        records each contacted peer in `waiting_for_reply_from` until it replies,
        cancels, or times out.
        """
        if not view:
            log(
                logging.WARNING,
                "[NodeApp:%s] No available peers for communication at round"
                " %s, step %s",
                self.name,
                round_num,
                step_in_round,
            )
            return
        try:
            if self._rng.random() < self.run_config.communication_probability:

                request = self.create_aggregate_request(
                    action=(
                        Action.PUSHPULL
                        if self.run_config.protocol == Mode.PUSHPULL
                        else Action.PUSH
                    ),
                    source_node_id=self.id,
                    round_number=round_num,
                    msg=self.create_message(
                        message_type=MessageType.TRAIN,
                        config=self.train_config,
                    ),
                    exchange_id=uuid.uuid4().hex,
                )

                n_nodes_to_share = self.run_config.n_nodes_to_share or 1
                peers_to_contact = self._rng.sample(
                    view, min(n_nodes_to_share, len(view))
                )

                log(
                    logging.INFO,
                    "Node %s retrieved list of nodes %s at round %s - "
                    "Communication step %s/%s.",
                    self.id,
                    peers_to_contact,
                    round_num,
                    step_in_round,
                    self.run_config.n_aggregation_steps,
                )

                for peer_id in peers_to_contact:
                    self._send_request(request, destination=peer_id)

        except Exception as exc:  # pylint: disable=broad-exception-caught
            log(
                logging.ERROR,
                "[NodeApp:%s] Communication attempt failed at round %s, step %s: %s",
                self.name,
                round_num,
                step_in_round,
                exc,
            )

    @staticmethod
    def _average_array_records(local: ArrayRecord, peer: ArrayRecord) -> ArrayRecord:
        """Return an equal-weight average of two ``ArrayRecord``s.

        This is a lightweight P2P-specific helper that avoids the central-FL
        validation logic inside ``FedAvg.aggregate_train`` (which requires
        exactly one ``MetricRecord`` with a ``num-examples`` key – constraints
        that do not apply in a gossip/push-pull setting).
        """
        averaged: dict[str, Array] = {}
        # Keep the key order: apps may consume the record as a list of arrays
        for key in dict.fromkeys([*local.keys(), *peer.keys()]):
            local_arr = local.get(key)
            peer_arr = peer.get(key)

            if local_arr is not None and peer_arr is not None:
                local_np = local_arr.numpy()
                # Halve before adding, as the sum may overflow the storage dtype
                avg_np = np.asarray(local_np * 0.5 + peer_arr.numpy() * 0.5)
                # Halving turns integers (e.g., counters) into floats: convert back
                if np.issubdtype(local_np.dtype, np.integer):
                    avg_np = np.rint(avg_np).astype(local_np.dtype)
                averaged[key] = Array(avg_np)
            elif local_arr is not None:
                averaged[key] = local_arr
            elif peer_arr is not None:
                averaged[key] = peer_arr
        return ArrayRecord(averaged)

    def _update_own_parameters(self, request: AggregateRequest) -> None:
        """Merge local weights with the peer's weights using equal-weight averaging."""
        log(
            logging.INFO,
            "[NodeApp:%s] Updating parameters from message by %s",
            self.name,
            request.source_node_id,
        )
        if request.msg is None:
            return

        peer_record = request.msg.content
        peer_arrays = peer_record.array_records.get(self.strategy.arrayrecord_key)
        if peer_arrays is None:
            log(
                logging.WARNING,
                "[NodeApp:%s] Peer message from %s has no ArrayRecord — "
                "skipping parameter update.",
                self.name,
                request.source_node_id,
            )
            return

        self.arrays = self._average_array_records(self.arrays, peer_arrays)

    def _store_arrays_from_message(self, message: Message) -> None:
        """Update local arrays from callback result when arrays are returned."""
        returned_arrays = message.content.array_records.get(
            self.strategy.arrayrecord_key
        )
        if returned_arrays is not None:
            self.arrays = returned_arrays

    def _is_expected_reply(self, request: AggregateRequest) -> bool:
        """Return whether request answers the outstanding exchange with its sender."""
        pending = self.waiting_for_reply_from.get(request.source_node_id)
        return pending is not None and pending[0] == request.exchange_id

    def _handle_pushpull_request(self, request: AggregateRequest) -> None:
        """Handle incoming PUSHPULL request.

        The request is accepted, i.e., answered with the local arrays and merged, unless
        this node is waiting for other peers. In that case, it is cancelled.

        If this node is waiting for the sender itself, both contacted each other and the
        request also stands for the reply to the outstanding exchange. It must still be
        answered: the sender may have cancelled that exchange before starting this one,
        and would then wait for a reply until it times out. If it did not, both our
        request and our answer reach it, and it only takes the first one into account:
        after our request, it no longer expects an answer, and the answer tells it to
        ignore our request (`completed_exchange_id`).
        """
        own_exchange_id, _ = self.waiting_for_reply_from.get(
            request.source_node_id, (None, 0.0)
        )
        if (
            not self.waiting_for_reply_from
            or request.source_node_id in self.waiting_for_reply_from
        ):
            agg_request = self.create_aggregate_request(
                action=Action.PUSH,
                source_node_id=self.id,
                round_number=self.current_round if self.current_round > 0 else 1,
                msg=self.create_message(
                    message_type=MessageType.TRAIN,
                    config=self.train_config,
                ),
                exchange_id=request.exchange_id,
                completed_exchange_id=own_exchange_id,
            )
            self._send_request(agg_request, destination=request.source_node_id)
            self._update_own_parameters(request)
            self.waiting_for_reply_from.pop(request.source_node_id, None)
            return

        agg_request = self.create_aggregate_request(
            action=Action.CANCEL,
            source_node_id=self.id,
            round_number=self.current_round,
            exchange_id=request.exchange_id,
        )
        self._send_request(agg_request, destination=request.source_node_id)

    def _handle_push_request(self, request: AggregateRequest) -> None:
        """Handle incoming PUSH request."""
        if self._is_expected_reply(request):
            self._update_own_parameters(request)
            del self.waiting_for_reply_from[request.source_node_id]
            # The peer had also contacted us: ignore its request if it is still on its
            # way, as merging it too would count the arrays of the peer twice
            if request.completed_exchange_id is not None:
                request_key = (
                    request.source_node_id,
                    Action.PUSHPULL,
                    request.completed_exchange_id,
                )
                self._handled_requests[request_key] = self._now()

    def _handle_cancel_request(self, request: AggregateRequest) -> None:
        """Handle incoming CANCEL request."""
        if self._is_expected_reply(request):
            del self.waiting_for_reply_from[request.source_node_id]

    def _send_request(self, request: AggregateRequest, destination: str) -> None:
        """Send a request to a peer and track the reply expected for a PUSHPULL."""
        self.send_message(
            message=self.aggregate_request_to_str(request),
            destination=destination,
            timeout=self.timeout,
        )

        if (
            self.run_config.protocol == Mode.PUSHPULL
            and request.action == Action.PUSHPULL
        ):
            self.waiting_for_reply_from[destination] = (
                request.exchange_id,
                self._now(),
            )


def load_nodeapp_configs_from_pyproject(
    pyproject_path: str | Path,
) -> dict[str, dict[str, Any]]:
    """Load per-subject NodeApp configurations from `pyproject.toml`.

    Supported layout:

    .. code-block:: toml

        [tool.flwr.nodeapp]
        default-timeout = 30

        [tool.flwr.nodeapp.apps.trainer]
        subject = "trainer"
        timeout = 20
        train = "my_pkg.node_apps:train_trainer"
        evaluate = "my_pkg.node_apps:evaluate_trainer"

        [tool.flwr.nodeapp.apps.trainer.config]
        local-epochs = 2

    Parameters
    ----------
    pyproject_path : str | Path
        Path to the `pyproject.toml` file.

    Returns
    -------
    Dict[str, Dict[str, Any]]
        Mapping `{subject: {"timeout": int, "run_config": dict}}`.
    """
    path = Path(pyproject_path)
    with open(path, "rb") as fh:
        data = tomllib.load(fh)

    tool = data.get("tool", {})
    flwr = tool.get("flwr", {}) if isinstance(tool, dict) else {}
    nodeapp = flwr.get("nodeapp", {}) if isinstance(flwr, dict) else {}
    if not isinstance(nodeapp, dict):
        return {}

    default_timeout = int(nodeapp.get("default-timeout", 30))
    apps = nodeapp.get("apps", {})
    if not isinstance(apps, dict):
        return {}

    result: dict[str, dict[str, Any]] = {}
    for app_key, app_cfg in apps.items():
        if not isinstance(app_cfg, dict):
            continue
        subject = str(app_cfg.get("subject", app_key))
        timeout = int(app_cfg.get("timeout", default_timeout))
        run_config = app_cfg.get("config", {})
        if not isinstance(run_config, dict):
            run_config = {}

        result[subject] = {
            "timeout": timeout,
            "run_config": run_config,
            "train": app_cfg.get("train"),
            "evaluate": app_cfg.get("evaluate"),
        }

    return result


def _load_handler(spec: str) -> NodeFn:
    """Load handler callable from a `<module>:<symbol>` spec."""
    if ":" not in spec:
        raise ValueError(
            f"Invalid handler mapping '{spec}'. Expected '<module>:<function>'."
        )
    module_name, symbol_name = spec.split(":", maxsplit=1)
    module = importlib.import_module(module_name)
    handler = getattr(module, symbol_name, None)
    if handler is None or not callable(handler):
        raise ValueError(
            f"Handler '{symbol_name}' not found or not callable in '{module_name}'."
        )
    return cast(NodeFn, handler)


def _load_object(spec: str) -> Any:
    """Load object from a `<module>:<symbol>` spec."""
    if ":" not in spec:
        raise ValueError(
            f"Invalid object mapping '{spec}'. Expected '<module>:<symbol>'."
        )

    module_name, symbol_name = spec.split(":", maxsplit=1)
    module = importlib.import_module(module_name)
    obj = getattr(module, symbol_name, None)
    if obj is None:
        raise ValueError(f"Object '{symbol_name}' not found in '{module_name}'.")
    return obj


def _load_nodeapps_from_components(
    pyproject_path: str | Path,
) -> dict[str, NodeApp]:
    """Load NodeApp objects from `[tool.flwr.app.components]` nodeapp entries.

    Expected layout:

    .. code-block:: toml

        [tool.flwr.app.components]
        nodeapp1 = "my_pkg.node_app:app1"
        nodeapp2 = "my_pkg.node_app:app2"
    """
    path = Path(pyproject_path)
    with open(path, "rb") as fh:
        data = tomllib.load(fh)

    tool = data.get("tool", {})
    flwr = tool.get("flwr", {}) if isinstance(tool, dict) else {}
    app = flwr.get("app", {}) if isinstance(flwr, dict) else {}
    components = app.get("components", {}) if isinstance(app, dict) else {}

    if not isinstance(components, dict):
        return {}

    result: dict[str, NodeApp] = {}
    for component_name, spec in components.items():
        if not str(component_name).startswith("nodeapp"):
            continue
        if not isinstance(spec, str):
            continue

        loaded = _load_object(spec)
        if not isinstance(loaded, NodeApp):
            raise ValueError(
                f"Component '{component_name}' must reference a NodeApp instance. "
                f"Got: {type(loaded).__name__}"
            )
        result[str(component_name)] = loaded

    return result


def create_nodeapps_from_pyproject(
    pyproject_path: str | Path,
) -> dict[str, NodeApp]:
    """Create NodeApp instances from `pyproject.toml` configuration.

    Parameters
    ----------
    pyproject_path : str | Path
        Path to the `pyproject.toml` file.

    Returns
    -------
    Dict[str, NodeApp]
        Mapping of NodeApps. Keys are the component names (e.g., `nodeapp1`) for apps
        loaded from `[tool.flwr.app.components]`, which takes precedence, and the
        subjects for apps created from `[tool.flwr.nodeapp.apps.*]`.
    """
    # Preferred mode: load pre-built NodeApp objects from
    # [tool.flwr.app.components] entries named nodeapp*.
    component_apps = _load_nodeapps_from_components(pyproject_path)
    if component_apps:
        return component_apps

    # Backward-compatible mode: construct NodeApp objects from
    # [tool.flwr.nodeapp.apps.*] mapping.
    configs = load_nodeapp_configs_from_pyproject(pyproject_path)
    apps: dict[str, NodeApp] = {}
    for subject, cfg in configs.items():
        run_config_from_file = cfg.get("run_config", {})
        if not isinstance(run_config_from_file, dict):
            run_config_from_file = {}

        dl_fields = {field.name for field in dataclasses.fields(DLRunConfig)}
        dl_run_config = {
            key: value
            for key, value in run_config_from_file.items()
            if key in dl_fields
        }
        dl_run_config.setdefault("rounds", 1)
        train_config = {
            key: value
            for key, value in run_config_from_file.items()
            if key not in dl_fields
        }

        app = NodeApp(
            subject=subject,
            initial_arrays=ArrayRecord({}),
            timeout=int(cfg.get("timeout", 30)),
            run_config=dl_run_config,
            train_config=ConfigRecord(train_config),
        )

        train_spec = cfg.get("train")
        if isinstance(train_spec, str) and train_spec:
            app.train()(_load_handler(train_spec))

        evaluate_spec = cfg.get("evaluate")
        if isinstance(evaluate_spec, str) and evaluate_spec:
            app.evaluate()(_load_handler(evaluate_spec))

        apps[subject] = app

    return apps
