"""Flower ClientApp for the CRAFT experiments."""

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
from flwr.clientapp import ClientApp

from .dataset import federation, loader
from .model import make_model
from .utils import resolve_device

app = ClientApp()


@app.query("partition_id")
def get_partition_id(message: Message, context: Context) -> Message:
    """Report the node's partition and the simulation's full population."""
    config = ConfigRecord(
        {
            "partition-id": context.node_config["partition-id"],
            "num-partitions": context.node_config["num-partitions"],
        }
    )
    return Message(RecordDict({"config": config}), reply_to=message)


@app.train()
def train(message: Message, context: Context) -> Message:
    """Run local SGD on the client partition assigned by Flower."""
    cfg = context.run_config
    name = str(cfg["dataset"])
    cid = int(context.node_config["partition-id"])
    count = int(context.node_config["num-partitions"])
    settings = message.content.config_records["config"]
    if count != settings["num-clients"]:
        raise ValueError("The simulation and ServerApp must use the same client count.")

    # Use the zero-based training index so each logical client gets the same seed
    # across simulation workers and decay starts in Flower round 2.
    round_index = cast(int, settings["server-round"]) - 1
    seed = int(cfg["seed"])
    torch.manual_seed(seed + round_index * count + cid)
    torch.set_num_threads(1)
    device = resolve_device(str(cfg["device"]))
    model = make_model(name, str(cfg["model"])).to(device)
    model.load_state_dict(message.content.array_records["arrays"].to_torch_state_dict())
    fds = federation(name, count, float(cfg["alpha"]), seed)
    batches = loader(fds, name, cid, int(cfg["batch-size"]), train=True)

    learning_rate = float(cfg["client-lr"]) * float(cfg["lr-decay"]) ** round_index
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    for _ in range(int(cfg["local-epochs"])):
        for batch in batches:
            optimizer.zero_grad()
            logits = model(batch["image"].to(device))
            torch.nn.functional.cross_entropy(
                logits, batch["label"].to(device)
            ).backward()
            optimizer.step()

    # CRAFT uses sample counts for weighting and partition IDs for stable reply order.
    metrics = MetricRecord({"num-examples": len(batches.dataset), "partition-id": cid})
    records = RecordDict(
        {"arrays": ArrayRecord(model.cpu().state_dict()), "metrics": metrics}
    )
    return Message(records, reply_to=message)
