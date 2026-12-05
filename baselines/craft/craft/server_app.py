"""Flower ServerApp for CRAFT training and evaluation."""

from typing import cast

import torch
from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy.strategy_utils import sample_nodes

from .dataset import federation
from .evaluation import EvaluationData
from .model import make_model
from .strategy import Craft
from .utils import client_accuracy_metrics, resolve_device

app = ServerApp()


def _discover_partitions(grid: Grid, nodes: list[int]) -> dict[int, int]:
    """Map each logical partition to its node for this simulation run."""
    # Ask each node once before sampling so routing addresses stay out of the RNG.
    requests = [
        Message(RecordDict(), message_type="query.partition_id", dst_node_id=node)
        for node in nodes
    ]
    replies = list(grid.send_and_receive(requests, timeout=300))

    # Require one reply from every node and exactly one node per partition.
    if len(replies) != len(nodes) or any(reply.has_error() for reply in replies):
        raise RuntimeError(
            "Partition discovery requires a successful reply from every node."
        )
    node_by_partition = {
        cast(int, reply.content.config_records["config"]["partition-id"]): (
            reply.metadata.src_node_id
        )
        for reply in replies
    }
    if node_by_partition.keys() != set(range(len(nodes))) or set(
        node_by_partition.values()
    ) != set(nodes):
        raise RuntimeError(
            "Partition discovery requires a unique node for each partition."
        )
    return node_by_partition


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Run CRAFT training and evaluate the global model on client holdouts."""
    cfg = context.run_config
    seed = int(cfg["seed"])
    torch.manual_seed(seed)
    torch.set_num_threads(2)

    # Check the simulation population before using it to partition the dataset.
    _, nodes = sample_nodes(grid, min_available_nodes=1, sample_size=0)
    count = len(nodes)
    expected = int(cfg["num-clients"])
    active = int(cfg["active-clients"])
    if expected and expected != count:
        raise ValueError(
            f"Running with {count} SuperNodes, but num-clients={expected}. "
            "Set num-supernodes in the simulation's federation config."
        )
    if not 1 <= active <= count:
        raise ValueError(
            "active-clients must be between 1 and the number of SuperNodes."
        )

    name = str(cfg["dataset"])
    device = resolve_device(str(cfg["device"]))
    model = make_model(name, str(cfg["model"])).to(device)
    rounds = int(cfg["num-server-rounds"])
    every = int(cfg["eval-every"])
    merged_batch_size = int(cfg.get("eval-merged-batch-size", 1024))
    if min(rounds, every, int(cfg["local-epochs"]), int(cfg["batch-size"])) < 1:
        raise ValueError(
            "Rounds, evaluation interval, epochs and batch size must be positive."
        )
    if merged_batch_size < 0:
        raise ValueError("eval-merged-batch-size must be nonnegative.")

    # Resolve node addresses for this run before handing sampling to the strategy.
    node_by_partition = _discover_partitions(grid, nodes)
    strategy = Craft(model, float(cfg["server-lr"]), node_by_partition, active, seed)
    fds = federation(name, count, float(cfg["alpha"]), seed)
    evaluator = make_model(name, str(cfg["model"])).to(device).eval()
    evaluation_data: EvaluationData | None = None

    @torch.no_grad()
    def evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
        nonlocal evaluation_data
        if server_round not in (0, 1, rounds) and server_round % every:
            return None

        # Reuse the same preprocessed holdouts for all scheduled evaluations.
        if evaluation_data is None:
            evaluation_data = EvaluationData(fds, name, count, merged_batch_size)
        evaluator.load_state_dict(arrays.to_torch_state_dict())
        predictions = evaluation_data.predict(evaluator, device)
        correct = evaluation_data.correct_counts(predictions)
        # Give each client equal weight regardless of the size of its holdout.
        accuracies = [
            matches / size
            for matches, size in zip(correct, evaluation_data.client_sizes, strict=True)
        ]
        return client_accuracy_metrics(accuracies)

    strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord(model.state_dict()),
        num_rounds=rounds,
        train_config=ConfigRecord({"num-clients": count}),
        evaluate_fn=evaluate,
    )
