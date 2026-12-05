"""CRAFT aggregation for the Flower ServerApp."""

from collections.abc import Iterable
from typing import cast

from flwr.app import ArrayRecord, Message, MetricRecord, RecordDict
from flwr.serverapp.strategy import FedAvg
from torch.nn import Module

from .aggregation import CRAFT


class Craft(FedAvg):
    """Reuse Flower's client sampling and reply validation for CRAFT rounds."""

    def __init__(
        self, model: Module, server_lr: float, count: int, active: int
    ) -> None:
        super().__init__(
            fraction_train=active / count,
            min_train_nodes=active,
            min_available_nodes=count,
            fraction_evaluate=0.0,
        )
        self.state = model.state_dict()
        self.craft = CRAFT(model, server_lr)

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
