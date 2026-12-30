"""holdout: A Flower / MONAI app."""

import torch
from flwr.app import ArrayRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg

from holdout.task import held_out_loader, load_model, test_func

# Create ServerApp
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Main entry point for the ServerApp."""

    # Read run config
    fraction_train: float = context.run_config["fraction-train"]
    num_rounds: int = context.run_config["num-server-rounds"]

    # Load global model
    torch.manual_seed(42)
    model = load_model()
    arrays = ArrayRecord(model.state_dict())

    # Initialize FedAvg strategy
    strategy = FedAvg(fraction_train=fraction_train)

    # Start strategy, run FedAvg for `num_rounds`
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        num_rounds=num_rounds,
    )

    # Open the reserved split only after the final aggregation.
    model.load_state_dict(result.arrays.to_torch_state_dict())
    loader = held_out_loader(context.run_config["batch-size"])
    _, accuracy = test_func(model, loader, torch.device("cpu"))
    print(f"Held-out accuracy: {accuracy:.4f} ({len(loader.dataset)} images)")
