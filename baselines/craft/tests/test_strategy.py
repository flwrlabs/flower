"""Tests for CRAFT client sampling."""

from unittest.mock import Mock

import pytest
import torch
from flwr.app import ArrayRecord, ConfigRecord, MessageType
from flwr.serverapp import Grid
from flwr.supercore.task_identity import TaskIdentity

from craft.strategy import Craft


def test_training_samples_logical_partitions_across_simulations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the sampled partitions stable across different node assignments."""
    monkeypatch.setattr(TaskIdentity, "_task_id", 1)
    monkeypatch.setattr(TaskIdentity, "_run_id", 1)
    monkeypatch.setattr(TaskIdentity, "_node_id", 1)
    model = torch.nn.Linear(2, 1, bias=False)
    arrays = ArrayRecord(model.state_dict())
    grid = Mock(spec=Grid)
    schedules = []

    for nodes in ({0: 12, 1: 34, 2: 56, 3: 78}, {3: 10, 0: 32, 1: 76, 2: 54}):
        strategy = Craft(
            model, server_lr=0.1, node_by_partition=nodes, active=2, seed=77
        )
        partition_by_node = {node: partition for partition, node in nodes.items()}
        schedule = []
        for server_round in range(1, 5):
            messages = list(
                strategy.configure_train(server_round, arrays, ConfigRecord(), grid)
            )
            partitions = [
                partition_by_node[msg.metadata.dst_node_id] for msg in messages
            ]
            assert len(partitions) == len(set(partitions)) == 2
            for message in messages:
                assert message.metadata.message_type == MessageType.TRAIN
                assert (
                    message.content.config_records["config"]["server-round"]
                    == server_round
                )
            schedule.append(partitions)
        schedules.append(schedule)

    assert schedules[0] == schedules[1]
    assert len({tuple(sorted(partitions)) for partitions in schedules[0]}) > 1
