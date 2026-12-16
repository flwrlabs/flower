"""Flower ServerApp for CRAFT training and evaluation."""

from time import monotonic, sleep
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

from .dataset import federation
from .evaluation import EvaluationData
from .model import make_model
from .strategy import Craft
from .utils import client_accuracy_metrics, resolve_device

app = ServerApp()


def _wait_for_nodes(grid: Grid, expected: int, deadline: float) -> list[int]:
    """Wait for the requested population without blocking startup indefinitely."""
    # Simulation registers nodes individually while the ServerApp is starting.
    while len(nodes := list(grid.get_node_ids())) < expected:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Expected {expected} SuperNodes, but only {len(nodes)} came online. "
                "Check num-supernodes in the simulation's federation config."
            )
        sleep(min(1.0, remaining))
    return nodes


def _query_partitions(
    grid: Grid, nodes: list[int], deadline: float
) -> dict[int, ConfigRecord]:
    """Read each requested node's partition metadata within the startup deadline."""
    requests = [
        Message(RecordDict(), message_type="query.partition_id", dst_node_id=node)
        for node in nodes
    ]
    replies = list(
        grid.send_and_receive(requests, timeout=max(0.0, deadline - monotonic()))
    )

    # Require one successful reply from each requested node.
    if len(replies) != len(nodes) or any(reply.has_error() for reply in replies):
        raise RuntimeError(
            "Partition discovery requires a successful reply from every node."
        )
    configs = {
        reply.metadata.src_node_id: reply.content.config_records["config"]
        for reply in replies
    }
    if configs.keys() != set(nodes):
        raise RuntimeError(
            "Partition discovery received replies from unexpected nodes."
        )
    return configs


def _discover_partitions(grid: Grid, expected: int) -> dict[int, int]:
    """Wait for the full simulation and map each partition to its node."""
    if expected < 0:
        raise ValueError("num-clients must be nonnegative.")

    # Learn the declared population from a client when using automatic sizing.
    deadline = monotonic() + 300
    if expected == 0:
        first_node = _wait_for_nodes(grid, 1, deadline)[0]
        config = _query_partitions(grid, [first_node], deadline)[first_node]
        expected = cast(int, config["num-partitions"])

    # Check the declared size as well as the snapshot in case nodes are still joining.
    nodes = _wait_for_nodes(grid, expected, deadline)
    configs = _query_partitions(grid, nodes, deadline)
    if len(nodes) != expected or any(
        config["num-partitions"] != expected for config in configs.values()
    ):
        raise ValueError(
            f"Expected {expected} SuperNodes, but the simulation population differs. "
            "Check num-supernodes in the simulation's federation config."
        )
    node_by_partition = {
        cast(int, config["partition-id"]): node for node, config in configs.items()
    }
    if node_by_partition.keys() != set(range(expected)):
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

    # Confirm the complete population before partitioning data or sampling clients.
    node_by_partition = _discover_partitions(grid, int(cfg["num-clients"]))
    count = len(node_by_partition)
    active = int(cfg["active-clients"])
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

    strategy = Craft(
        model,
        server_lr=float(cfg["server-lr"]),
        node_by_partition=node_by_partition,
        active=active,
        seed=seed,
    )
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
