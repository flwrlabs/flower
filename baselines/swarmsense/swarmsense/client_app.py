"""swarmsense: A Flower Baseline."""

from typing import cast

import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from swarmsense.dataset import load_partition
from swarmsense.model import SwarmSenseNode
from swarmsense.model import train as train_fn
from swarmsense.utils import byzantine_ids, client_seed, dataset_config

# Flower ClientApp
app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train locally and return the model (poisoned if this node is an attacker)."""
    cfg = context.run_config
    dcfg = dataset_config(cfg)
    pid = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    x, y = load_partition(dcfg, pid, num_partitions)
    server_round = cast(int, msg.content.config_records["config"]["server-round"])

    # Load the global model received from the server.
    global_state = msg.content.array_records["arrays"].to_torch_state_dict()
    model = SwarmSenseNode()
    model.load_state_dict(global_state)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    train_loss = train_fn(
        model,
        x,
        y,
        epochs=int(cfg["local-epochs"]),
        batch_size=int(cfg["batch-size"]),
        lr=float(cfg["learning-rate"]),
        weight_decay=float(cfg["weight-decay"]),
        device=device,
        seed=client_seed(int(dcfg["seed"]), pid, server_round),
    )

    # Work with the update (new - global) so poisoning acts on it.
    local_state = {k: v.cpu() for k, v in model.state_dict().items()}
    update = {
        k: (v - global_state[k]) if v.is_floating_point() else v
        for k, v in local_state.items()
    }
    attackers = byzantine_ids(
        num_partitions, float(cfg["byzantine-fraction"]), int(dcfg["seed"])
    )
    if pid in attackers:
        # Scaled sign-flip model poisoning.
        update = {
            k: -3.0 * v if v.is_floating_point() else v for k, v in update.items()
        }
    new_state = {
        k: (global_state[k] + v) if v.is_floating_point() else v
        for k, v in update.items()
    }

    # The partition id lets the server place this node in its cluster.
    content = RecordDict(
        {
            "arrays": ArrayRecord(new_state),
            "metrics": MetricRecord(
                {"train-loss": train_loss, "num-examples": len(y), "partition-id": pid}
            ),
        }
    )
    return Message(content=content, reply_to=msg)
