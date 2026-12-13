"""swarmsense: A Flower Baseline."""

from pathlib import Path

import torch
from flwr.app import ArrayRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from swarmsense.dataset import load_eval
from swarmsense.model import SwarmSenseNode, test
from swarmsense.strategy import SwarmSense
from swarmsense.utils import dataset_config, save_history

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Run SwarmSense or FedAvg with centralized evaluation of the global model."""
    cfg = context.run_config
    dcfg = dataset_config(cfg)
    num_rounds = int(cfg["num-server-rounds"])
    num_nodes = int(cfg["num-nodes"])
    torch.manual_seed(int(dcfg["seed"]))
    initial = ArrayRecord(SwarmSenseNode().state_dict())

    # Every node trains in every round; evaluation is centralized only.
    strategy: FedAvg
    if cfg["strategy"] == "swarmsense":
        strategy = SwarmSense(
            cluster_size=int(cfg["cluster-size"]),
            rho=float(cfg["pheromone-decay"]),
            fraction_train=1.0,
            fraction_evaluate=0.0,
            min_train_nodes=num_nodes,
            min_available_nodes=num_nodes,
        )
    else:
        strategy = FedAvg(
            fraction_train=1.0,
            fraction_evaluate=0.0,
            min_train_nodes=num_nodes,
            min_available_nodes=num_nodes,
        )

    # Validation split each round, test split after the last round.
    tag = (
        f"{cfg['strategy']}_{dcfg['name']}_byz{cfg['byzantine-fraction']}"
        f"_dp{int(bool(cfg['dp-enabled']))}_s{dcfg['seed']}"
    )
    history: list[dict] = []

    def evaluate(server_round: int, arrays: ArrayRecord) -> MetricRecord:
        split = "test" if server_round == num_rounds else "val"
        x, y = load_eval(dcfg, split)
        model = SwarmSenseNode()
        model.load_state_dict(arrays.to_torch_state_dict())
        loss, metrics = test(model, x, y, torch.device("cpu"))
        history.append({"round": server_round, "split": split, "loss": loss, **metrics})
        save_history(history, Path(str(cfg["results-dir"])) / f"{tag}.json")
        return MetricRecord({"loss": loss, **metrics})

    strategy.start(
        grid=grid,
        initial_arrays=initial,
        num_rounds=num_rounds,
        evaluate_fn=evaluate,
    )
