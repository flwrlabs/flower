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
"""QFedAvg tests."""


import numpy as np
import pytest

from flwr.app import Array, ArrayRecord, Message
from flwr.common import NDArray

from .qfedavg import QFedAvg
from .strategy_utils_test import create_mock_reply

GLOBAL_WEIGHT = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
LOCAL_WEIGHTS = [
    np.array([[0.5, 2.5], [2.0, 4.5]], dtype=np.float32),
    np.array([[1.5, 1.0], [3.5, 3.0]], dtype=np.float32),
]
LOSSES = [0.5, 2.0]


def _create_record(weight: NDArray, counter: NDArray | None) -> ArrayRecord:
    """Create an ArrayRecord, optionally with a BatchNorm-like counter."""
    arrays = {"weight": Array(weight)}
    if counter is not None:
        arrays["bn.num_batches_tracked"] = Array(counter)
    return ArrayRecord(arrays)


def _aggregate(
    q: float,
    global_counter: NDArray | None = None,
    local_counters: list[NDArray] | None = None,
) -> dict[str, NDArray]:
    """Run one QFedAvg aggregation and return the new global arrays."""
    strategy = QFedAvg(client_learning_rate=0.1, q=q)
    strategy.current_arrays = _create_record(GLOBAL_WEIGHT, global_counter)
    replies: list[Message] = []
    for i, (weight, loss) in enumerate(zip(LOCAL_WEIGHTS, LOSSES, strict=True)):
        counter = local_counters[i] if local_counters is not None else None
        reply = create_mock_reply(_create_record(weight, counter), num_examples=1)
        reply.content.metric_records["metrics"]["train_loss"] = loss
        replies.append(reply)

    arrays, _ = strategy.aggregate_train(1, replies)

    assert arrays is not None
    return {key: array.numpy() for key, array in arrays.items()}


def test_aggregate_train_float_arrays() -> None:
    """Test aggregate with float arrays only."""
    # Prepare: Compute expected weight from the q-FedAvg update rule
    q, lipschitz = 0.2, 10.0
    sum_delta = np.zeros((2, 2))
    sum_h = 0.0
    for weight, loss in zip(LOCAL_WEIGHTS, LOSSES, strict=True):
        grad = lipschitz * (GLOBAL_WEIGHT - weight)
        sum_delta += loss**q * grad
        sum_h += q * loss ** (q - 1) * np.sum(grad**2) + lipschitz * loss**q

    # Execute
    actual = _aggregate(q)

    # Assert
    np.testing.assert_allclose(
        actual["weight"], GLOBAL_WEIGHT - sum_delta / sum_h, rtol=1e-6
    )


@pytest.mark.parametrize("q", [0.0, 0.2, 1.0])
@pytest.mark.parametrize("dtype", [np.int64, np.uint8, np.bool_])
def test_aggregate_train_non_float_arrays_keep_weights(
    q: float, dtype: type[np.generic]
) -> None:
    """Test that integer and bool arrays don't change how weights are aggregated."""
    expected = _aggregate(q)

    actual = _aggregate(
        q,
        global_counter=np.array(0, dtype=dtype),
        local_counters=[np.array(100, dtype=dtype), np.array(200, dtype=dtype)],
    )

    np.testing.assert_array_equal(actual["weight"], expected["weight"])


@pytest.mark.parametrize("dtype", [np.int64, np.uint8])
def test_aggregate_train_averages_integer_arrays(dtype: type[np.generic]) -> None:
    """Test that integer arrays are averaged when q is zero and keep their dtype."""
    actual = _aggregate(
        q=0.0,
        global_counter=np.array(10, dtype=dtype),
        local_counters=[np.array(110, dtype=dtype), np.array(212, dtype=dtype)],
    )

    counter = actual["bn.num_batches_tracked"]
    assert counter.shape == ()
    assert counter.dtype == dtype
    assert counter == 161
