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
"""Tests for adaptive-clipping central DP strategies."""

import math
from typing import Literal
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.common import Code, FitRes, NDArrays, Scalar, Status, ndarrays_to_parameters
from flwr.server.client_manager import ClientManager
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import dp_adaptive_clipping as legacy_dp
from flwr.server.strategy.fedavg import FedAvg as LegacyFedAvg
from flwr.supercore.differential_privacy import KEY_NORM_BIT, compute_stdv
from flwr.supercore.task_identity import TaskIdentity

from ..grid import Grid
from .dp_adaptive_clipping import (
    DifferentialPrivacyAdaptiveBase,
    DifferentialPrivacyClientSideAdaptiveClipping,
    DifferentialPrivacyServerSideAdaptiveClipping,
)
from .fedavg import FedAvg

ApiType = Literal["serverapp", "legacy"]
ClippingMode = Literal["server_side", "client_side"]

INITIAL_CLIPPING_NORM = 2.0
TARGET_CLIPPED_QUANTILE = 0.3
CLIP_NORM_LR = 0.5


@pytest.fixture(autouse=True)
def task_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the task identity used by strategy message tests."""
    monkeypatch.setattr(TaskIdentity, "_task_id", 123)
    monkeypatch.setattr(TaskIdentity, "_run_id", 456)
    monkeypatch.setattr(TaskIdentity, "_node_id", 789)


def _serverapp_reply(update: float, client_side: bool) -> Mock:
    value = min(update, INITIAL_CLIPPING_NORM) if client_side else update
    metrics = MetricRecord({"num-examples": 1.0})
    if client_side:
        metrics[KEY_NORM_BIT] = int(update > INITIAL_CLIPPING_NORM)
    reply = Mock(spec=Message)
    reply.content = RecordDict(
        {
            "arrays": ArrayRecord([np.array([value])]),
            "metrics": metrics,
        }
    )
    reply.has_error.return_value = False
    return reply


def _legacy_client_manager(num_clients: int) -> MagicMock:
    proxies = []
    for cid in range(num_clients):
        proxy = Mock(spec=ClientProxy)
        proxy.cid = str(cid)
        proxies.append(proxy)
    manager = MagicMock(spec=ClientManager)
    manager.sample.return_value = proxies
    manager.num_available.return_value = num_clients
    return manager


def _legacy_fit_res(update: float, client_side: bool) -> FitRes:
    value = min(update, INITIAL_CLIPPING_NORM) if client_side else update
    metrics: dict[str, Scalar] = (
        {KEY_NORM_BIT: update > INITIAL_CLIPPING_NORM} if client_side else {}
    )
    return FitRes(
        status=Status(code=Code.OK, message="Ok"),
        parameters=ndarrays_to_parameters([np.array([value])]),
        num_examples=1,
        metrics=metrics,
    )


def _run_serverapp_round(
    clipping_mode: ClippingMode,
    updates: list[float],
    noise_multiplier: float,
    clipped_count_stddev: float,
) -> tuple[float, float]:
    num_clients = len(updates)
    client_side = clipping_mode == "client_side"
    wrapper_cls: type[DifferentialPrivacyAdaptiveBase] = (
        DifferentialPrivacyClientSideAdaptiveClipping
        if client_side
        else DifferentialPrivacyServerSideAdaptiveClipping
    )
    wrapper = wrapper_cls(
        strategy=FedAvg(
            min_train_nodes=num_clients,
            min_available_nodes=num_clients,
        ),
        noise_multiplier=noise_multiplier,
        num_sampled_clients=num_clients,
        initial_clipping_norm=INITIAL_CLIPPING_NORM,
        target_clipped_quantile=TARGET_CLIPPED_QUANTILE,
        clip_norm_lr=CLIP_NORM_LR,
        clipped_count_stddev=clipped_count_stddev,
    )
    grid = Mock(spec=Grid)
    grid.get_node_ids.return_value = list(range(1, num_clients + 1))
    list(
        wrapper.configure_train(1, ArrayRecord([np.array([0.0])]), ConfigRecord(), grid)
    )
    replies = [_serverapp_reply(u, client_side) for u in updates]
    wrapper.aggregate_train(1, replies)
    return wrapper.clipping_norm, wrapper.noise_multiplier


def _run_legacy_round(
    clipping_mode: ClippingMode,
    updates: list[float],
    noise_multiplier: float,
    clipped_count_stddev: float,
) -> tuple[float, float]:
    num_clients = len(updates)
    client_side = clipping_mode == "client_side"
    wrapper_cls = (
        legacy_dp.DifferentialPrivacyClientSideAdaptiveClipping
        if client_side
        else legacy_dp.DifferentialPrivacyServerSideAdaptiveClipping
    )
    wrapper = wrapper_cls(
        strategy=LegacyFedAvg(
            min_fit_clients=num_clients,
            min_available_clients=num_clients,
        ),
        noise_multiplier=noise_multiplier,
        num_sampled_clients=num_clients,
        initial_clipping_norm=INITIAL_CLIPPING_NORM,
        target_clipped_quantile=TARGET_CLIPPED_QUANTILE,
        clip_norm_lr=CLIP_NORM_LR,
        clipped_count_stddev=clipped_count_stddev,
    )
    base_params = ndarrays_to_parameters([np.array([0.0])])
    instructions = wrapper.configure_fit(
        1, base_params, _legacy_client_manager(num_clients)
    )
    results = [
        (proxy, _legacy_fit_res(u, client_side))
        for (proxy, _), u in zip(instructions, updates, strict=True)
    ]
    wrapper.aggregate_fit(1, results, [])
    return wrapper.clipping_norm, wrapper.noise_multiplier


def _run_round(
    api: ApiType,
    clipping_mode: ClippingMode,
    updates: list[float],
    noise_multiplier: float = 0.0,
    clipped_count_stddev: float = 0.0,
) -> tuple[float, float]:
    if api == "serverapp":
        return _run_serverapp_round(
            clipping_mode, updates, noise_multiplier, clipped_count_stddev
        )
    return _run_legacy_round(
        clipping_mode, updates, noise_multiplier, clipped_count_stddev
    )


@pytest.mark.parametrize("api", ["serverapp", "legacy"])
@pytest.mark.parametrize("clipping_mode", ["server_side", "client_side"])
def test_threshold_increases_when_too_many_updates_clipped(
    api: ApiType,
    clipping_mode: ClippingMode,
) -> None:
    """Threshold should grow when clipped fraction exceeds the target quantile."""
    # 2 of 4 updates clipped (0.5 > 0.3 target; also fails if target is inverted).
    updates = [5.0, 5.0, 0.5, 0.5]
    final_norm, _ = _run_round(api, clipping_mode, updates)

    expected = INITIAL_CLIPPING_NORM * math.exp(
        CLIP_NORM_LR * (0.5 - TARGET_CLIPPED_QUANTILE)
    )
    assert final_norm > INITIAL_CLIPPING_NORM
    assert final_norm == pytest.approx(expected)


@pytest.mark.parametrize("api", ["serverapp", "legacy"])
@pytest.mark.parametrize("clipping_mode", ["server_side", "client_side"])
def test_threshold_decreases_when_too_few_updates_clipped(
    api: ApiType,
    clipping_mode: ClippingMode,
) -> None:
    """Threshold should shrink when clipped fraction is below the target quantile."""
    # 0 of 4 updates clipped (0.0 < 0.3 target).
    updates = [0.5, 0.5, 0.5, 0.5]
    final_norm, _ = _run_round(api, clipping_mode, updates)

    expected = INITIAL_CLIPPING_NORM * math.exp(
        CLIP_NORM_LR * (0.0 - TARGET_CLIPPED_QUANTILE)
    )
    assert final_norm < INITIAL_CLIPPING_NORM
    assert final_norm == pytest.approx(expected)


@pytest.mark.parametrize("api", ["serverapp", "legacy"])
@pytest.mark.parametrize("clipping_mode", ["server_side", "client_side"])
def test_noise_uses_pre_update_threshold(
    api: ApiType,
    clipping_mode: ClippingMode,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Noise added to aggregated updates must use the pre-update threshold."""
    updates = [0.5, 0.5, 0.5, 0.5]
    recorded_stdvs: list[float] = []

    def record_noise(_arrays: NDArrays, std_dev: float) -> None:
        recorded_stdvs.append(std_dev)

    def zero_count_noise(loc: float = 0.0, _scale: float = 1.0) -> float:
        return float(loc)

    monkeypatch.setattr("numpy.random.normal", zero_count_noise)
    monkeypatch.setattr(
        "flwr.serverapp.strategy.dp_adaptive_clipping.add_gaussian_noise_inplace",
        record_noise,
    )
    monkeypatch.setattr(
        "flwr.supercore.differential_privacy.add_gaussian_noise_inplace",
        record_noise,
    )

    final_norm, effective_noise_multiplier = _run_round(
        api,
        clipping_mode,
        updates,
        noise_multiplier=0.5,
        clipped_count_stddev=1.0,
    )

    expected_norm = INITIAL_CLIPPING_NORM * math.exp(
        CLIP_NORM_LR * (0.0 - TARGET_CLIPPED_QUANTILE)
    )
    expected_stdv = compute_stdv(
        effective_noise_multiplier, INITIAL_CLIPPING_NORM, len(updates)
    )
    assert final_norm < INITIAL_CLIPPING_NORM
    assert final_norm == pytest.approx(expected_norm)
    assert recorded_stdvs == [pytest.approx(expected_stdv)]
