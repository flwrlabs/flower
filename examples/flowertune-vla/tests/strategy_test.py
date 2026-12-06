"""The strategies must keep an fp32 global model while exchanging wire-precision arrays."""

from __future__ import annotations

import numpy as np
import pytest
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict

from flowertune_vla.config import build_run_config
from flowertune_vla.strategy import make_strategy


@pytest.fixture(autouse=True)
def task_identity(monkeypatch):
    """Recent Flower releases stamp each message with the identity of the running task."""
    try:
        from flwr.supercore.task_identity import TaskIdentity
    except ImportError:  # flwr 1.30, the release the GR00T environment uses
        return
    for name, value in (("_task_id", 1), ("_run_id", 2), ("_node_id", 3)):
        monkeypatch.setattr(TaskIdentity, name, value)


class _Grid:
    """Two connected nodes; the strategies only ask a grid for its node ids here."""

    def get_node_ids(self):
        return [11, 22]


def _strategy(algorithm="fedavg", start_round=0, **strategy_cfg):
    cfg = build_run_config(
        {
            "name": "test",
            "backend": {"name": "mock"},
            "data": {"num_clients": 2},
            "fl": {
                "strategy": {"name": algorithm, **strategy_cfg},
                "num_rounds": 4,
                "local_steps": 1,
            },
        }
    )
    return make_strategy(cfg, start_round)


def _global():
    return ArrayRecord({"w": Array(np.array([1.0, 2.0, 3.0], dtype=np.float32))})


def _replies(messages, deltas, examples=(1, 3)):
    replies = []
    for partition_id, (message, delta, n) in enumerate(zip(messages, deltas, examples)):
        metrics = MetricRecord(
            {
                "loss": float(partition_id),
                "num-examples": n,
                "partition-id": partition_id,
            }
        )
        arrays = ArrayRecord({"w": Array(np.full(3, delta, dtype=np.float16))})
        replies.append(
            Message(
                content=RecordDict({"arrays": arrays, "metrics": metrics}),
                reply_to=message,
            )
        )
    return replies


def test_broadcast_is_cast_to_wire_precision():
    strategy = _strategy(start_round=3)

    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))

    assert len(messages) == 2
    assert messages[0].content["arrays"]["w"].numpy().dtype == np.float16
    assert dict(messages[0].content["config"]) == {"start-round": 3, "server-round": 1}


def test_aggregation_adds_the_weighted_mean_delta_to_the_fp32_model():
    strategy = _strategy()
    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))

    arrays, metrics = strategy.aggregate_train(1, _replies(messages, deltas=(1.0, 3.0)))

    # Weights 1/4 and 3/4 give a mean delta of 2.5.
    result = arrays["w"].numpy()
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [3.5, 4.5, 5.5])
    assert metrics["loss"] == pytest.approx(0.75)
    assert strategy.client_losses == {"c0": 0.0, "c1": 1.0}
    assert strategy.client_samples == {"c0": 1, "c1": 3}


def test_small_deltas_survive_the_weighted_sum():
    strategy = _strategy()
    zeros = ArrayRecord({"w": Array(np.zeros(3, dtype=np.float32))})
    messages = list(strategy.configure_train(1, zeros, ConfigRecord(), _Grid()))
    # Half of the smallest positive fp16 value rounds to zero in fp16, but not in fp32.
    tiny = float(np.nextafter(np.float16(0), np.float16(1)))
    assert np.float16(tiny) * np.float16(0.5) == 0

    arrays, _ = strategy.aggregate_train(
        1, _replies(messages, deltas=(tiny, 0.0), examples=(1, 1))
    )

    np.testing.assert_array_equal(
        arrays["w"].numpy(), np.full(3, tiny / 2, dtype=np.float32)
    )


def test_a_missing_client_update_fails_the_round():
    strategy = _strategy()
    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))

    with pytest.raises(RuntimeError, match="1/2 usable updates"):
        strategy.aggregate_train(1, _replies(messages, deltas=(1.0, 3.0))[:1])


def test_fedprox_sends_the_proximal_coefficient():
    strategy = _strategy("fedprox", mu=0.01)

    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))

    assert messages[0].content["config"]["proximal-mu"] == 0.01


def test_fedadam_steps_the_fp32_model_and_restores_its_state():
    strategy = _strategy(
        "fedadam", server_lr=0.1, server_betas=[0.9, 0.99], server_eps=0.001
    )
    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))

    arrays, _ = strategy.aggregate_train(1, _replies(messages, deltas=(1.0, 1.0)))

    result = arrays["w"].numpy()
    assert result.dtype == np.float32
    # A positive mean delta moves every weight up, by the server step rather than by the delta.
    assert np.all(result > _global()["w"].numpy())
    assert not np.allclose(result, _global()["w"].numpy() + 1.0)

    resumed = _strategy(
        "fedadam",
        start_round=1,
        server_lr=0.1,
        server_betas=[0.9, 0.99],
        server_eps=0.001,
    )
    resumed.load_server_optimizer_state(strategy.server_optimizer_state())
    np.testing.assert_array_equal(resumed.m_t["w"], strategy.m_t["w"])
    with pytest.raises(ValueError, match="optimizer state"):
        _strategy("fedadam").load_server_optimizer_state(None)
