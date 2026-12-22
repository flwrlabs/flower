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
"""Tests for model quantization utilities."""


import numpy as np

from .quantization import dequantize, quantize

CLIPPING_RANGE = 8.0
TARGET_RANGE = 1 << 16


def test_dequantize_scalar_matches_one_element_array() -> None:
    """Dequantize a 0-d array to the same value as a shape-(1,) array."""
    quantized = [np.array(12345, dtype=np.int64), np.array([12345], dtype=np.int64)]

    dequantized = dequantize(quantized, CLIPPING_RANGE, TARGET_RANGE)
    scalar, vector = dequantized[0], dequantized[1]

    expected = 12345 * 2 * CLIPPING_RANGE / TARGET_RANGE - CLIPPING_RANGE
    assert isinstance(scalar, np.ndarray)
    assert scalar.shape == ()
    np.testing.assert_allclose(scalar, expected)
    np.testing.assert_allclose(vector, [expected])


def test_dequantize_scalar_can_be_updated_in_place() -> None:
    """Allow in-place post-processing of 0-d results, as SecAgg+ does."""
    quantized = [np.array(12345, dtype=np.int64), np.array([12345], dtype=np.int64)]
    dequantized = dequantize(quantized, CLIPPING_RANGE, TARGET_RANGE)
    before = [vec.copy() for vec in dequantized]

    # Same post-processing as `SecAggPlusWorkflow.unmask_stage`
    for vec in dequantized:
        vec += -CLIPPING_RANGE
        vec *= 1.5

    np.testing.assert_allclose(dequantized[0], (before[0] - CLIPPING_RANGE) * 1.5)
    np.testing.assert_allclose(dequantized[1], (before[1] - CLIPPING_RANGE) * 1.5)


def test_quantize_dequantize_scalar_round_trip() -> None:
    """Recover a scalar parameter within one quantization step."""
    parameters = [np.array(-2.5), np.array([-2.5])]

    restored = dequantize(
        quantize(parameters, CLIPPING_RANGE, TARGET_RANGE),
        CLIPPING_RANGE,
        TARGET_RANGE,
    )

    step = 2 * CLIPPING_RANGE / TARGET_RANGE
    assert restored[0].shape == ()
    np.testing.assert_allclose(restored[0], -2.5, atol=step)
    np.testing.assert_allclose(restored[1], [-2.5], atol=step)
