"""Cache the original client holdouts for repeated server-side evaluation."""

import torch
from flwr_datasets import FederatedDataset
from torch import Tensor
from torch.nn import Module
from torch.utils.data import DataLoader

from .dataset import loader

CLIENT_BATCH_SIZE = 512


class EvaluationData:
    """Keep inputs and labels in the original client and sample order."""

    def __init__(
        self,
        fds: FederatedDataset,
        name: str,
        count: int,
        merged_batch_size: int,
    ) -> None:
        # Cache the deterministic transforms without advancing the evaluation RNG.
        with torch.random.fork_rng(devices=[]):
            clients = [
                list(loader(fds, name, cid, CLIENT_BATCH_SIZE, train=False))
                for cid in range(count)
            ]
        self.client_sizes = [
            sum(len(batch["label"]) for batch in batches) for batches in clients
        ]
        self.labels = torch.cat(
            [batch["label"] for batches in clients for batch in batches]
        )

        if merged_batch_size:
            # Contiguous client ranges preserve counts across batch boundaries.
            images = torch.cat(
                [batch["image"] for batches in clients for batch in batches]
            )
            self.merged_batches = images.split(merged_batch_size)
            self.client_loaders = []
        else:
            # Iterating one loader per client preserves both batch shapes and RNG draws.
            self.client_loaders = [
                DataLoader([batch["image"] for batch in batches], batch_size=None)
                for batches in clients
            ]
            self.merged_batches = ()

    def predict(self, model: Module, device: torch.device) -> Tensor:
        """Return one predicted class per holdout sample, in client order."""
        if self.merged_batches:
            return torch.cat(
                [
                    model(images.to(device)).argmax(1).cpu()
                    for images in self.merged_batches
                ]
            )
        return torch.cat(
            [
                model(images.to(device)).argmax(1).cpu()
                for batches in self.client_loaders
                for images in batches
            ]
        )

    def correct_counts(self, predictions: Tensor) -> list[int]:
        """Count correct predictions over each client's original sample range."""
        correct = predictions == self.labels
        return [int(client.sum().item()) for client in correct.split(self.client_sizes)]
