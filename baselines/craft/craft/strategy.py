"""CRAFT aggregation for the Flower ServerApp."""

from collections.abc import Iterable
from logging import DEBUG, INFO
from random import Random
from typing import cast

from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Message,
    MessageType,
    MetricRecord,
    RecordDict,
)
from flwr.common import log
from flwr.serverapp import Grid
from flwr.serverapp.strategy import FedAvg
from torch.nn import Module

from .aggregation import CRAFT


class Craft(FedAvg):
    """Sample logical clients and reuse Flower's messaging and reply validation."""

    def __init__(
        self,
        model: Module,
        *,
        server_lr: float,
        node_by_partition: dict[int, int],
        active: int,
        seed: int,
    ) -> None:
        count = len(node_by_partition)
        super().__init__(
            fraction_train=active / count,
            min_train_nodes=active,
            min_available_nodes=count,
            fraction_evaluate=0.0,
        )
        # Keep client selection independent of node IDs and other random draws.
        self.node_by_partition = node_by_partition
        self.sampler = Random(seed)
        self.state = model.state_dict()
        self.craft = CRAFT(model, server_lr)

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        """Select partitions and send training tasks to their simulation nodes."""
        # Sample a fixed logical population before resolving the transport addresses.
        partitions = self.sampler.sample(
            range(len(self.node_by_partition)), self.min_train_nodes
        )
        node_ids = [self.node_by_partition[partition] for partition in partitions]
        log(
            INFO,
            "configure_train: Sampled %s partitions (out of %s)",
            len(partitions),
            len(self.node_by_partition),
        )
        log(DEBUG, "Round %s training partitions: %s", server_round, partitions)

        # Preserve FedAvg's training payload, including the round used for client SGD.
        config["server-round"] = server_round
        record = RecordDict(
            {self.arrayrecord_key: arrays, self.configrecord_key: config}
        )
        return self._construct_messages(record, node_ids, MessageType.TRAIN)

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[ArrayRecord, MetricRecord]:
        """Aggregate the same number of replies as the configured paper experiment."""
        valid, errors = self._check_and_log_replies(replies, is_train=True)
        if errors or len(valid) != self.min_train_nodes:
            raise RuntimeError(
                f"Round {server_round}: got {len(valid)}/{self.min_train_nodes} "
                "training replies."
            )

        # A stable partition order makes the numerical projection independent of
        # reply arrival order. Only the sample count belongs in the round metrics.
        records = sorted((message.content for message in valid), key=_partition_id)
        states = [
            record.array_records[self.arrayrecord_key].to_torch_state_dict()
            for record in records
        ]
        counts = [
            cast(int, record.metric_records["metrics"][self.weighted_by_key])
            for record in records
        ]
        self.state = self.craft.aggregate(self.state, states, counts)
        return ArrayRecord(self.state), MetricRecord(
            {self.weighted_by_key: sum(counts)}
        )


def _partition_id(record: RecordDict) -> int:
    return cast(int, record.metric_records["metrics"]["partition-id"])
