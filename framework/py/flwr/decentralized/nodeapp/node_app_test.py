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
"""Unit tests for decentralized NodeApp."""

# pylint: disable=protected-access

from __future__ import annotations

import random
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from flwr.app import Context
from flwr.app.message.array import Array
from flwr.app.message.arrayrecord import ArrayRecord
from flwr.app.message.configrecord import ConfigRecord
from flwr.app.message.message import Message
from flwr.app.message_type import MessageType
from flwr.clientapp.typing import ClientAppCallable
from flwr.common import RecordDict
from flwr.decentralized.common.message import AggregateRequest
from flwr.decentralized.common.typing import Action
from flwr.decentralized.nodeapp import (
    NodeApp,
    create_nodeapps_from_pyproject,
    load_nodeapp_configs_from_pyproject,
)
from flwr.decentralized.nodeapp.node_app import _load_handler, _load_object

TRAIN_CALLS: list[str] = []
EVAL_CALLS: list[str] = []


COMPONENT_APP1 = NodeApp(subject="component_app1", run_config={"local-epochs": 3})
COMPONENT_APP2 = NodeApp(subject="component_app2", run_config={"batch-size": 16})


def mapped_train_handler(message: str, **kwargs: Any) -> None:
    """Record a train call; loaded by name from pyproject.toml."""
    del kwargs
    TRAIN_CALLS.append(message)


def mapped_evaluate_handler(message: str, **kwargs: Any) -> None:
    """Record an evaluate call; loaded by name from pyproject.toml."""
    del kwargs
    EVAL_CALLS.append(message)


def test_train_decorator_registered_via_periodic_run() -> None:
    """Register train callback and ensure periodic_run dispatches it."""
    app = NodeApp(subject="trainer", run_config={"local-epochs": 2})
    calls: list[str] = []

    @app.train()  # type: ignore[arg-type]
    def train(message: str, **kwargs: Any) -> None:
        del kwargs
        calls.append(message)

    app.periodic_run(view=[], node_id="node-1")

    assert len(calls) == 1


def test_legacy_callback_only_receives_declared_kwargs() -> None:
    """Legacy callbacks without **kwargs should not receive extra arguments."""
    app = NodeApp(subject="trainer", run_config={"local-epochs": 2})
    calls: list[tuple[str, dict[str, Any]]] = []

    @app.train()  # type: ignore[arg-type]
    def train(message: str, run_config: dict[str, Any]) -> None:
        calls.append((message, run_config))

    app.periodic_run(view=[], node_id="node-1")

    assert len(calls) == 1
    assert calls[0][0] == ""
    assert calls[0][1]["local-epochs"] == 2


def test_legacy_callbacks_receive_runtime_node_id() -> None:
    """Periodic callbacks should be able to identify the node they run on."""
    app = NodeApp(subject="trainer", id="me")
    calls: list[tuple[str, str]] = []

    @app.train()  # type: ignore[arg-type]
    def train(node_id: str) -> None:
        calls.append(("train", node_id))

    @app.evaluate()  # type: ignore[arg-type]
    def evaluate(node_id: str) -> None:
        calls.append(("evaluate", node_id))

    for _ in range(app.cycles):
        app.periodic_run(view=[])

    assert calls == [("train", "me"), ("evaluate", "me")]


def test_context_parameter_can_have_any_name() -> None:
    """ClientApp-style callbacks should not depend on their parameter names."""
    app = NodeApp(subject="trainer", train_config=ConfigRecord({"lr": 0.1}))
    calls: list[Any] = []

    @app.train()
    def train(msg: Message, runtime_context: Context) -> Message:
        calls.append(runtime_context.run_config)
        return msg

    @app.evaluate()
    def evaluate(msg: Message, _: Context) -> Message:
        calls.append(msg.metadata.message_type)
        return msg

    for _ in range(app.cycles):
        app.periodic_run(view=[])

    assert calls == [{"lr": 0.1}, MessageType.EVALUATE]


def test_legacy_callback_may_have_extra_optional_parameters() -> None:
    """Optional parameters unknown to the runtime should keep their default."""
    app = NodeApp(subject="trainer")
    calls: list[tuple[str, bool]] = []

    @app.train()  # type: ignore[arg-type]
    def train(message: str, verbose: bool = False) -> None:
        calls.append((message, verbose))

    app.periodic_run(view=[])

    assert calls == [("", False)]


def test_mods_wrap_legacy_callbacks() -> None:
    """Mods should not change the arguments received by legacy callbacks."""
    calls: list[tuple[str, Any, Any]] = []

    def mod(msg: Message, context: Context, call_next: ClientAppCallable) -> Message:
        calls.append(("mod", context.run_config, context.node_config["node-id"]))
        return call_next(msg, context)

    prototype = NodeApp(
        subject="trainer",
        train_config=ConfigRecord({"lr": 0.1}),
        eval_config=ConfigRecord({"batch-size": 64}),
        mods=[mod],
    )

    @prototype.train(mods=[mod])  # type: ignore[arg-type]
    def train(message: str, run_config: dict[str, Any], node_id: str) -> None:
        assert message == ""
        calls.append(("train", run_config, node_id))

    @prototype.evaluate()  # type: ignore[arg-type]
    def evaluate(run_config: dict[str, Any], app: NodeApp) -> None:
        calls.append(("evaluate", run_config, app.id))

    # Callbacks must refer to the clone running them, not to the prototype
    app = prototype.for_node(partition_id=0, num_partitions=1)
    app.id = "me"
    for _ in range(app.cycles):
        app.periodic_run(view=[])

    assert calls == [
        ("mod", {"lr": 0.1}, "me"),
        ("mod", {"lr": 0.1}, "me"),
        ("train", {"lr": 0.1}, "me"),
        ("mod", {"batch-size": 64}, "me"),
        ("evaluate", {"batch-size": 64}, "me"),
    ]


def test_context_preserves_empty_run_config() -> None:
    """Only a missing run config should fall back to the training config."""
    app = NodeApp(subject="trainer", train_config=ConfigRecord({"batch-size": 32}))

    assert not app.create_context(run_config=app.eval_config).run_config
    assert app.create_context().run_config == {"batch-size": 32}


def test_periodic_run_invokes_train_callback_when_registered() -> None:
    """Periodic run should call train callback with periodic marker."""
    app = NodeApp(subject="periodic")
    called = {"value": False}

    @app.train()  # type: ignore[arg-type]
    def train(message: str, **kwargs: Any) -> None:
        del message
        del kwargs
        called["value"] = True

    app.periodic_run(view=["a", "b"], node_id="node-1")

    assert called["value"] is True


def test_training_round_persists_callback_returned_arrays() -> None:
    """Store arrays returned by ClientApp-style train callback for gossip."""
    app = NodeApp(
        subject="trainer",
        run_config={"rounds": 2},
        initial_arrays=ArrayRecord({"w": Array(np.asarray([0.0], dtype=np.float32))}),
    )

    @app.train()
    def train(message: Message, context: object) -> Message:
        del message, context
        updated_arrays = ArrayRecord({"w": Array(np.asarray([5.0], dtype=np.float32))})
        response = app.create_message(
            message_type=MessageType.TRAIN,
            config=app.train_config,
        )
        response.content = RecordDict(
            {
                app.strategy.arrayrecord_key: updated_arrays,
            }
        )
        return response

    app._training_round(1)

    np.testing.assert_allclose(app.arrays["w"].numpy(), np.asarray([5.0]))


def test_average_array_records_adopts_peer_when_local_is_empty() -> None:
    """Adopt peer tensors when local ArrayRecord does not yet contain keys."""
    local = ArrayRecord({})
    peer = ArrayRecord({"w": Array(np.asarray([3.0], dtype=np.float32))})

    averaged = NodeApp._average_array_records(local, peer)

    assert "w" in averaged
    np.testing.assert_allclose(averaged["w"].numpy(), np.asarray([3.0]))


def test_average_array_records_preserves_key_order() -> None:
    """Keep local keys in order, then append peer-only keys."""
    names = [f"layer-{i}" for i in range(10)]
    local = ArrayRecord({name: Array(np.zeros(1)) for name in names})
    peer = ArrayRecord({name: Array(np.zeros(1)) for name in ["b", *names[::-1], "a"]})

    averaged = NodeApp._average_array_records(local, peer)

    assert list(averaged.keys()) == [*names, "b", "a"]


@pytest.mark.parametrize(
    "dtype,local,peer,expected",
    [
        ("int8", 100, 100, 100),
        ("int64", 3, 6, 4),
        ("float16", 40000, 40000, 40000),
        ("float32", 1, 2, 1.5),
    ],
)
def test_average_array_records_preserves_dtype_without_overflow(
    dtype: str, local: float, peer: float, expected: float
) -> None:
    """Average within the range of the storage dtype and return the same dtype."""
    averaged = NodeApp._average_array_records(
        ArrayRecord({"w": Array(np.array([local], dtype=dtype))}),
        ArrayRecord({"w": Array(np.array([peer], dtype=dtype))}),
    )["w"].numpy()

    assert averaged.dtype == dtype
    assert averaged.tolist() == [expected]


def test_average_array_records_merges_union_of_keys() -> None:
    """Average shared keys and preserve non-overlapping keys from both sides."""
    local = ArrayRecord(
        {
            "w": Array(np.asarray([2.0], dtype=np.float32)),
            "local_only": Array(np.asarray([7.0], dtype=np.float32)),
        }
    )
    peer = ArrayRecord(
        {
            "w": Array(np.asarray([6.0], dtype=np.float32)),
            "peer_only": Array(np.asarray([9.0], dtype=np.float32)),
        }
    )

    averaged = NodeApp._average_array_records(local, peer)

    assert set(averaged.keys()) == {"w", "local_only", "peer_only"}
    np.testing.assert_allclose(averaged["w"].numpy(), np.asarray([4.0]))
    np.testing.assert_allclose(averaged["local_only"].numpy(), np.asarray([7.0]))
    np.testing.assert_allclose(averaged["peer_only"].numpy(), np.asarray([9.0]))


def test_load_nodeapp_configs_from_pyproject(tmp_path: Path) -> None:
    """Load multiple NodeApp subject configs from pyproject TOML."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        "\n".join(
            [
                "[tool.flwr.nodeapp]",
                "default-timeout = 33",
                "",
                "[tool.flwr.nodeapp.apps.trainer]",
                'subject = "trainer"',
                "timeout = 20",
                "",
                "[tool.flwr.nodeapp.apps.trainer.config]",
                "local-epochs = 2",
                "lr = 0.1",
                "",
                "[tool.flwr.nodeapp.apps.evaluator]",
                'subject = "evaluator"',
                "",
                "[tool.flwr.nodeapp.apps.evaluator.config]",
                "batch-size = 64",
            ]
        )
    )

    configs = load_nodeapp_configs_from_pyproject(pyproject)

    assert set(configs.keys()) == {"trainer", "evaluator"}
    assert configs["trainer"]["timeout"] == 20
    assert configs["trainer"]["run_config"]["local-epochs"] == 2
    assert configs["evaluator"]["timeout"] == 33
    assert configs["evaluator"]["run_config"]["batch-size"] == 64


def test_create_nodeapps_from_pyproject(tmp_path: Path) -> None:
    """Instantiate NodeApp objects from pyproject configuration."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        "\n".join(
            [
                "[tool.flwr.nodeapp]",
                "default-timeout = 30",
                "",
                "[tool.flwr.nodeapp.apps.subject_a]",
                'subject = "subject_a"',
                "",
                "[tool.flwr.nodeapp.apps.subject_a.config]",
                "rounds = 5",
            ]
        )
    )

    apps = create_nodeapps_from_pyproject(pyproject)

    assert list(apps.keys()) == ["subject_a"]
    assert isinstance(apps["subject_a"], NodeApp)
    assert apps["subject_a"].run_config.rounds == 5


def test_create_nodeapps_from_pyproject_with_handler_mapping(tmp_path: Path) -> None:
    """Attach mapped train/evaluate handlers from pyproject import specs."""
    TRAIN_CALLS.clear()
    EVAL_CALLS.clear()

    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        "\n".join(
            [
                "[tool.flwr.nodeapp]",
                "default-timeout = 30",
                "",
                "[tool.flwr.nodeapp.apps.subject_a]",
                'subject = "subject_a"',
                f'train = "{__name__}:mapped_train_handler"',
                f'evaluate = "{__name__}:mapped_evaluate_handler"',
            ]
        )
    )

    apps = create_nodeapps_from_pyproject(pyproject)
    app = apps["subject_a"]

    # round 1 → train callback fires
    app._training_round(1)
    # round 2 → evaluate callback fires for round 1, then halts (rounds=1)
    app._training_round(2)

    assert len(TRAIN_CALLS) == 1
    assert len(EVAL_CALLS) == 1


def test_create_nodeapps_from_pyproject_components_style(tmp_path: Path) -> None:
    """Load pre-built NodeApp objects from [tool.flwr.app.components]."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        "\n".join(
            [
                "[tool.flwr.app.components]",
                'nodeapp1 = "flwr.decentralized.nodeapp.node_app_test:COMPONENT_APP1"',
                'nodeapp2 = "flwr.decentralized.nodeapp.node_app_test:COMPONENT_APP2"',
            ]
        )
    )

    apps = create_nodeapps_from_pyproject(pyproject)

    assert set(apps.keys()) == {"nodeapp1", "nodeapp2"}
    assert apps["nodeapp1"] is COMPONENT_APP1
    assert apps["nodeapp2"] is COMPONENT_APP2


def test_create_nodeapps_from_pyproject_components_style_invalid_type(
    tmp_path: Path,
) -> None:
    """Raise ValueError when a nodeapp component does not point to NodeApp."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        "\n".join(
            [
                "[tool.flwr.app.components]",
                'nodeapp1 = "pathlib:Path"',
            ]
        )
    )

    try:
        create_nodeapps_from_pyproject(pyproject)
        raised = False
    except ValueError:
        raised = True

    assert raised


def test_push_protocol_ignores_non_push_actions() -> None:
    """Ignore aggregate actions that are incompatible with PUSH protocol."""
    app = NodeApp(subject="trainer", run_config={"rounds": 2, "protocol": "push"})
    app.current_round = 1
    seen: list[str] = []

    app._update_own_parameters = (  # type: ignore[method-assign]
        lambda request: seen.append(request.action.value)
    )

    req = app.create_aggregate_request(
        action=Action.CANCEL,
        source_node_id="peer-a",
        round_number=1,
        msg=None,
    )

    app.handle_message(app.aggregate_request_to_str(req))

    assert not seen


def test_aggregate_request_deduplication_in_same_round() -> None:
    """Process at most once per (source, action, round) request tuple."""
    app = NodeApp(subject="trainer", run_config={"rounds": 2, "protocol": "push"})
    app.current_round = 1
    seen: list[str] = []

    app._update_own_parameters = (  # type: ignore[method-assign]
        lambda request: seen.append(request.source_node_id)
    )

    req = app.create_aggregate_request(
        action=Action.PUSH,
        source_node_id="peer-a",
        round_number=1,
        msg=None,
    )
    encoded = app.aggregate_request_to_str(req)

    app.handle_message(encoded)
    app.handle_message(encoded)

    assert seen == ["peer-a"]


def test_aggregate_request_deduplication_with_slower_peer() -> None:
    """Drop duplicates from a peer that is several rounds behind this node."""
    app = NodeApp(subject="trainer", run_config={"rounds": 5, "protocol": "push"})
    app.current_round = 4
    app.count_steps = 3 * app.run_config.get_steps_per_round()
    seen: list[str] = []

    app._update_own_parameters = (  # type: ignore[method-assign]
        lambda request: seen.append(request.source_node_id)
    )

    req = app.create_aggregate_request(
        action=Action.PUSH,
        source_node_id="peer-a",
        round_number=1,
        msg=app.create_message(message_type="train", config=app.train_config),
    )
    encoded = app.aggregate_request_to_str(req)

    app.handle_message(encoded)
    app.handle_message(encoded)
    assert seen == ["peer-a"]

    # Old entries are evicted, so the history stays bounded
    app.count_steps += app.timeout // app.elapsed_time + 1
    _receive(app, Action.PUSH, "peer-b")
    assert [key[0] for key in app._handled_requests] == ["peer-b"]


def test_aggregate_request_deduplication_allows_distinct_payloads() -> None:
    """Allow multiple requests when payload message differs within same round."""
    app = NodeApp(subject="trainer", run_config={"rounds": 2, "protocol": "push"})
    app.current_round = 1
    seen: list[str] = []

    app._update_own_parameters = (  # type: ignore[method-assign]
        lambda request: seen.append(request.msg.object_id if request.msg else "")
    )

    msg_a = app.create_message(message_type="train", config=app.train_config)
    msg_b = app.create_message(message_type="train", config=app.train_config)

    req_a = app.create_aggregate_request(
        action=Action.PUSH,
        source_node_id="peer-a",
        round_number=1,
        msg=msg_a,
    )
    req_b = app.create_aggregate_request(
        action=Action.PUSH,
        source_node_id="peer-a",
        round_number=1,
        msg=msg_b,
    )

    app.handle_message(app.aggregate_request_to_str(req_a))
    app.handle_message(app.aggregate_request_to_str(req_b))

    assert len(seen) == 2


def test_aggregate_handler_error_does_not_fallback_to_train_callback() -> None:
    """Aggregate handler errors should not trigger legacy event fallback."""
    app = NodeApp(subject="trainer", run_config={"rounds": 2})
    app.current_round = 1
    train_calls: list[str] = []

    @app.train()  # type: ignore[arg-type]
    def train(message: str, **kwargs: Any) -> None:
        del kwargs
        train_calls.append(message)

    app._handle_push_request = (  # type: ignore[method-assign]
        lambda request: (_ for _ in ()).throw(RuntimeError("boom"))
    )

    req = app.create_aggregate_request(
        action=Action.PUSH,
        source_node_id="peer-b",
        round_number=1,
        msg=None,
    )

    with pytest.raises(RuntimeError, match="boom"):
        app.handle_message(app.aggregate_request_to_str(req))

    assert not train_calls


def test_non_aggregate_payload_is_silently_ignored() -> None:
    """Non-AggregateRequest payloads are silently ignored; no exception raised."""
    app = NodeApp(subject="trainer")
    seen: list[str] = []

    @app.train()  # type: ignore[arg-type]
    def train(message: str, **kwargs: Any) -> None:
        del kwargs
        seen.append(message)

    app.handle_message('{"foo": "bar"}')
    app.handle_message("hello")

    assert not seen


def test_aggregate_request_with_empty_source_is_ignored() -> None:
    """Ignore aggregate requests that do not carry a source node id."""
    app = NodeApp(subject="trainer", run_config={"rounds": 2, "protocol": "push"})
    app.current_round = 1
    seen: list[str] = []

    app._update_own_parameters = (  # type: ignore[method-assign]
        lambda request: seen.append("called")
    )

    req = app.create_aggregate_request(
        action=Action.PUSH,
        source_node_id="",
        round_number=1,
        msg=None,
    )
    app.handle_message(app.aggregate_request_to_str(req))

    assert not seen


@pytest.mark.parametrize("spec", ["invalidspec", "pathlib:"])
def test_load_object_rejects_invalid_spec_format(spec: str) -> None:
    """`_load_object` should reject malformed `<module>:<symbol>` specs."""
    with pytest.raises(ValueError):
        _load_object(spec)


@pytest.mark.parametrize("spec", ["invalidspec", "pathlib:"])
def test_load_handler_rejects_invalid_spec_format(spec: str) -> None:
    """`_load_handler` should reject malformed `<module>:<symbol>` specs."""
    with pytest.raises(ValueError):
        _load_handler(spec)


@pytest.mark.parametrize("round_number", [0, 1, 2, 3])
def test_aggregate_request_round_validation(round_number: int) -> None:
    """Reject round_number < 1; accept any positive round."""
    app = NodeApp(subject="trainer", run_config={"rounds": 3})
    app.current_round = 2
    seen: list[AggregateRequest] = []

    app._handle_push_request = (  # type: ignore[method-assign]
        lambda request: seen.append(request)  # pylint: disable=unnecessary-lambda
    )

    req = app.create_aggregate_request(
        action=Action.PUSH,
        source_node_id="peer-b",
        round_number=round_number,
        msg=None,
    )

    app.handle_message(app.aggregate_request_to_str(req))

    expected = 0 if round_number < 1 else 1
    assert len(seen) == expected


def _create_pushpull_app(timeout: int = 30) -> tuple[NodeApp, list[tuple[Action, str]]]:
    """Return a push-pull NodeApp that always communicates, and its sent requests."""
    app = NodeApp(
        subject="trainer",
        initial_arrays=ArrayRecord({"w": Array(np.array([0.0]))}),
        run_config={
            "rounds": 10,
            "n_aggregation_steps": 4,
            "communication_probability": 1.0,
        },
        elapsed_time=2,
        timeout=timeout,
        id="me",
    )
    sent: list[tuple[Action, str]] = []

    def send_message(message: str, destination: str, timeout: int = 2) -> str:
        del timeout
        sent.append((app.aggregate_request_from_str(message).action, destination))
        return "message-id"

    app.send_message = send_message
    return app, sent


def _receive(
    app: NodeApp,
    action: Action,
    source: str,
    exchange_id: str | None = None,
    msg: Message | None = None,
) -> None:
    """Deliver a request to `app`."""
    request = app.create_aggregate_request(
        action, source, round_number=1, msg=msg, exchange_id=exchange_id
    )
    app.handle_message(app.aggregate_request_to_str(request))


def test_repeated_cancel_in_same_round_releases_node() -> None:
    """Every CANCEL should release the node, even within a single round."""
    app, sent = _create_pushpull_app()
    app.periodic_run(view=[])  # Training step

    for _ in range(2):
        app.periodic_run(view=["peer-a"])
        assert "peer-a" in app.waiting_for_reply_from
        exchange_id, _ = app.waiting_for_reply_from["peer-a"]
        _receive(app, Action.CANCEL, "peer-a", exchange_id)
        assert not app.waiting_for_reply_from

    _receive(app, Action.PUSHPULL, "peer-b")
    assert sent[-1] == (Action.PUSH, "peer-b")


def test_lost_reply_expires_after_timeout() -> None:
    """A peer that never replies should not block exchanges with other peers."""
    app, sent = _create_pushpull_app(timeout=4)  # 2 steps
    app.periodic_run(view=[])  # Training step
    app.periodic_run(view=["peer-a"])

    app.periodic_run(view=[])
    app.periodic_run(view=[])
    _receive(app, Action.PUSHPULL, "peer-b")
    assert sent[-1] == (Action.CANCEL, "peer-b")

    app.periodic_run(view=[])
    _receive(app, Action.PUSHPULL, "peer-c")
    assert sent[-1] == (Action.PUSH, "peer-c")


def test_unresponsive_peer_in_view_does_not_block_other_peers() -> None:
    """A silent peer should be left alone while pending, then for one more step."""
    app, sent = _create_pushpull_app(timeout=4)  # 2 steps
    app.periodic_run(view=[])  # Training step

    for _ in range(3):
        app.periodic_run(view=["peer-a"])
    assert sent == [(Action.PUSHPULL, "peer-a")]

    app.periodic_run(view=["peer-a"])  # Reply expires
    _receive(app, Action.PUSHPULL, "peer-b")
    assert sent[1:] == [(Action.PUSH, "peer-b")]

    app.periodic_run(view=["peer-a"])  # Training step
    app.periodic_run(view=["peer-a"])
    assert sent[-1] == (Action.PUSHPULL, "peer-a")


def test_zero_interval_uses_wall_clock_for_ages() -> None:
    """Without a pause between steps, many steps may run within the timeout."""
    app, _ = _create_pushpull_app(timeout=30)
    app.elapsed_time = 0
    msg = app.create_message("train", app.train_config)
    request = app.create_aggregate_request(Action.PUSH, "peer-b", 1, msg)

    with patch("flwr.decentralized.nodeapp.node_app.time.monotonic") as clock:
        clock.return_value = 100.0
        app.periodic_run(view=[])  # Training step
        app.periodic_run(view=["peer-a"])
        assert not app._is_duplicate_request(request)

        clock.return_value = 130.0
        for _ in range(40):
            app.periodic_run(view=[])
        assert "peer-a" in app.waiting_for_reply_from
        assert app._is_duplicate_request(request)

        clock.return_value = 130.1
        app.periodic_run(view=[])
        assert not app.waiting_for_reply_from
        assert not app._is_duplicate_request(request)


def test_late_replies_do_not_affect_newer_exchange() -> None:
    """Only replies to the outstanding exchange should be taken into account."""
    app, _ = _create_pushpull_app(timeout=2)  # 1 step
    reply = _create_pushpull_app()[0]
    reply.arrays = ArrayRecord({"w": Array(np.array([2.0]))})
    msg = reply.create_message("train", reply.train_config)

    app.periodic_run(view=[])  # Training step
    app.periodic_run(view=["peer-a"])
    old_id, _ = app.waiting_for_reply_from["peer-a"]
    while app.waiting_for_reply_from.get("peer-a", (old_id, 0))[0] == old_id:
        app.periodic_run(view=["peer-a"])
    new_id, _ = app.waiting_for_reply_from["peer-a"]

    _receive(app, Action.CANCEL, "peer-a", old_id)
    _receive(app, Action.PUSH, "peer-a", old_id, msg)
    assert "peer-a" in app.waiting_for_reply_from
    assert app.arrays["w"].numpy().tolist() == [0.0]

    msg = reply.create_message("train", reply.train_config)
    _receive(app, Action.PUSH, "peer-a", new_id, msg)
    assert not app.waiting_for_reply_from
    assert app.arrays["w"].numpy().tolist() == [1.0]


def _connect(*apps: NodeApp) -> list[tuple[NodeApp, str]]:
    """Queue the requests sent by `apps` as (destination, message) pairs."""
    queue: list[tuple[NodeApp, str]] = []
    apps_by_id = {app.id: app for app in apps}

    def send_message(message: str, destination: str, timeout: int = 2) -> str:
        del timeout
        queue.append((apps_by_id[destination], message))
        return "message-id"

    for app in apps:
        app.send_message = send_message
        app.periodic_run(view=[])  # Training step
    return queue


def _create_pushpull_pair() -> tuple[NodeApp, NodeApp, list[tuple[NodeApp, str]]]:
    """Return two connected apps holding 0.0 and 2.0, and their message queue."""
    app_a, app_b = _create_pushpull_app()[0], _create_pushpull_app()[0]
    app_a.id, app_b.id = "a", "b"
    app_b.arrays = ArrayRecord({"w": Array(np.array([2.0]))})
    return app_a, app_b, _connect(app_a, app_b)


def test_simultaneous_exchanges_merge_once_on_each_side() -> None:
    """Two nodes contacting each other at the same time should merge only once."""
    app_a, app_b, queue = _create_pushpull_pair()
    app_a.periodic_run(view=["b"])
    app_b.periodic_run(view=["a"])

    while queue:
        destination, message = queue.pop(0)
        destination.handle_message(message)

    for app in (app_a, app_b):
        assert not app.waiting_for_reply_from
        assert app.arrays["w"].numpy().tolist() == [1.0]


def test_reply_overtaking_simultaneous_request_merges_once() -> None:
    """A request already completed by the reply of its sender should be ignored."""
    app_a, app_b, queue = _create_pushpull_pair()
    app_a.periodic_run(view=["b"])
    app_b.periodic_run(view=["a"])
    _, request_a = queue.pop(0)
    _, request_b = queue.pop(0)

    app_a.handle_message(request_b)
    app_b.handle_message(queue.pop(0)[1])
    app_b.handle_message(request_a)

    assert not queue
    for app in (app_a, app_b):
        assert not app.waiting_for_reply_from
        assert app.arrays["w"].numpy().tolist() == [1.0]


def test_request_overtaking_cancel_is_answered() -> None:
    """A peer that cancelled our request, then contacted us, should get a reply."""
    app_a, app_b, queue = _create_pushpull_pair()
    app_b.waiting_for_reply_from["peer-c"] = ("other", 0)  # B is busy
    app_a.periodic_run(view=["b"])
    app_b.handle_message(queue.pop(0)[1])
    _, cancel = queue.pop(0)

    app_b.waiting_for_reply_from.clear()
    app_b.periodic_run(view=["a"])
    app_a.handle_message(queue.pop(0)[1])
    app_a.handle_message(cancel)
    app_b.handle_message(queue.pop(0)[1])

    for app in (app_a, app_b):
        assert not app.waiting_for_reply_from
        assert app.arrays["w"].numpy().tolist() == [1.0]


def test_replies_echo_exchange_id() -> None:
    """PUSH and CANCEL replies should carry the ID of the request they answer."""
    app, _ = _create_pushpull_app()
    replies: list[AggregateRequest] = []

    def send_message(message: str, destination: str, timeout: int = 2) -> str:
        del destination, timeout
        replies.append(app.aggregate_request_from_str(message))
        return "message-id"

    app.send_message = send_message

    _receive(app, Action.PUSHPULL, "peer-a", "first")
    app.waiting_for_reply_from["peer-c"] = ("other", 0)
    _receive(app, Action.PUSHPULL, "peer-b", "second")

    assert [(reply.action, reply.exchange_id) for reply in replies] == [
        (Action.PUSH, "first"),
        (Action.CANCEL, "second"),
    ]


def test_evaluation_error_does_not_stop_training() -> None:
    """A failing evaluate callback should not block the next rounds."""
    app = NodeApp(subject="trainer", run_config={"rounds": 3})
    trained: list[int] = []

    @app.train()
    def train(message: Message, context: Context) -> Message:
        del context
        trained.append(app.current_round)
        return message

    @app.evaluate()
    def evaluate(message: Message, context: Context) -> Message:
        raise ValueError("evaluation failed")

    for _ in range(app.cycles):
        app.periodic_run(view=[])

    assert trained == [1, 2, 3]


def test_final_evaluation_runs_once_without_aggregation_steps() -> None:
    """An app without aggregation steps has no last cycle but should stop working."""
    app = NodeApp(
        subject="trainer",
        run_config={"rounds": 2, "n_aggregation_steps": 0},
        elapsed_time=0,
    )
    evaluated: list[int] = []

    @app.evaluate()
    def evaluate(message: Message, context: Context) -> Message:
        del context
        evaluated.append(app.current_round - 1)
        return message

    for _ in range(6):
        app.periodic_run(view=[])

    assert evaluated == [1, 2]


def test_peer_selection_does_not_use_global_rng() -> None:
    """Creating and configuring an app should leave the global RNG untouched."""
    state = random.getstate()
    NodeApp(subject="trainer").for_node(partition_id=1, num_partitions=2)
    assert random.getstate() == state


def test_pending_replies_are_cleared_after_last_round() -> None:
    """A finished node should not keep cancelling requests from its peers."""
    app, sent = _create_pushpull_app()
    app.waiting_for_reply_from["peer-a"] = ("exchange", 0)

    app._training_round(11)
    _receive(app, Action.PUSHPULL, "peer-b")

    assert sent == [(Action.PUSH, "peer-b")]


def test_context_state_persists_across_rounds_and_callbacks() -> None:
    """State written by a callback should be visible to the following ones."""
    app = NodeApp(subject="trainer", run_config={"rounds": 2})
    seen: list[list[str]] = []

    @app.train()
    def train(message: Message, context: Context) -> Message:
        seen.append(list(context.state))
        context.state = RecordDict(
            {**context.state, f"train-{len(seen)}": ArrayRecord({})}
        )
        return message

    @app.evaluate()
    def evaluate(message: Message, context: Context) -> Message:
        seen.append(list(context.state))
        return message

    app._training_round(1)
    app._training_round(2)

    assert seen == [[], ["train-1"], ["train-1"]]


def test_context_state_is_not_shared_between_simulated_nodes() -> None:
    """Clones created for simulation should own their state."""
    app = NodeApp(subject="trainer")
    node_a, node_b = app.for_node(0, 2), app.for_node(1, 2)

    node_a.create_context().state["x"] = ArrayRecord({})

    assert list(node_a.state) == ["x"]
    assert not node_b.state
