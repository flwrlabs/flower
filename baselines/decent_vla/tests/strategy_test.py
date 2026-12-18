"""The strategies must keep an fp32 global model and exchange wire-precision arrays."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from flwr.app import Array, ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict

from decent_vla.config import build_run_config
from decent_vla.strategy import make_strategy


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
    for partition_id, (message, delta, n) in enumerate(
        zip(messages, deltas, examples, strict=False)
    ):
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
    """Check that the broadcast is fp16 and carries the run settings."""
    strategy = _strategy(start_round=3)

    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))

    assert len(messages) == 2
    assert messages[0].content["arrays"]["w"].numpy().dtype == np.float16
    assert dict(messages[0].content["config"]) == {
        "start-round": 3,
        "checkpointed-round": 2,
        "run-token": "",
        "run-identity": "",
        "server-round": 1,
    }


def test_aggregation_adds_the_weighted_mean_delta_to_the_fp32_model():
    """Check that the weighted mean delta is added to the fp32 model."""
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
    """Check that deltas below fp16 resolution survive aggregation."""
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
    """Check that a round with too few replies raises."""
    strategy = _strategy()
    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))

    with pytest.raises(RuntimeError, match="1/2 usable updates"):
        strategy.aggregate_train(1, _replies(messages, deltas=(1.0, 3.0))[:1])


def test_two_replies_from_one_partition_fail_the_round():
    """Check that two replies from one partition raise."""
    strategy = _strategy()
    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))
    replies = _replies(messages, deltas=(1.0, 3.0))
    replies[1].content["metrics"]["partition-id"] = 0

    with pytest.raises(RuntimeError, match=r"partitions \[0, 0\]"):
        strategy.aggregate_train(1, replies)


def test_an_update_of_another_shape_fails_the_round():
    """Check that an update of the wrong shape raises."""
    strategy = _strategy()
    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))
    replies = _replies(messages, deltas=(1.0, 3.0))
    # One value would broadcast over the three weights of the parameter.
    replies[1].content["arrays"] = ArrayRecord(
        {"w": Array(np.ones(1, dtype=np.float16))}
    )

    with pytest.raises(RuntimeError, match=r"shape \(1,\), the global model \(3,\)"):
        strategy.aggregate_train(1, replies)


def test_fedprox_sends_the_proximal_coefficient():
    """Check that FedProx sends proximal-mu to the clients."""
    strategy = _strategy("fedprox", mu=0.01)

    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))

    assert messages[0].content["config"]["proximal-mu"] == 0.01


def test_fedadam_steps_the_fp32_model_and_restores_its_state():
    """Check FedAdam's fp32 server step and its optimizer-state round trip."""
    strategy = _strategy(
        "fedadam", server_lr=0.1, server_betas=[0.9, 0.99], server_eps=0.001
    )
    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))

    arrays, _ = strategy.aggregate_train(1, _replies(messages, deltas=(1.0, 1.0)))

    result = arrays["w"].numpy()
    assert result.dtype == np.float32
    # A positive mean delta moves every weight up, by the server step rather than
    # by the delta.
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


def test_fedadam_checkpoint_holds_only_tensors(tmp_path):
    """The evaluation code loads server checkpoints with `weights_only=True`."""
    strategy = _strategy(
        "fedadam", server_lr=0.1, server_betas=[0.9, 0.99], server_eps=0.001
    )
    assert strategy.server_optimizer_state() is None  # before the first round
    messages = list(strategy.configure_train(1, _global(), ConfigRecord(), _Grid()))
    arrays, _ = strategy.aggregate_train(1, _replies(messages, deltas=(1.0, 1.0)))
    blob = {
        "state": arrays.to_torch_state_dict(),
        "round": 0,
        "optimizer": strategy.server_optimizer_state(),
    }
    torch.save(blob, tmp_path / "server_round_0001.pt")

    loaded = torch.load(tmp_path / "server_round_0001.pt", weights_only=True)

    resumed = _strategy(
        "fedadam",
        start_round=1,
        server_lr=0.1,
        server_betas=[0.9, 0.99],
        server_eps=0.001,
    )
    resumed.load_server_optimizer_state(loaded["optimizer"])
    assert isinstance(resumed.m_t["w"], np.ndarray)
    np.testing.assert_array_equal(resumed.m_t["w"], strategy.m_t["w"])
    np.testing.assert_array_equal(resumed.v_t["w"], strategy.v_t["w"])
