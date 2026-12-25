"""OrganAMNIST partitions and local training for a single-machine simulation."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from monai.networks.nets import DenseNet121
from torch.utils.data import DataLoader, TensorDataset


def load_model():
    """Create one output for each organ class."""
    return DenseNet121(spatial_dims=2, in_channels=1, out_channels=11)


def indices(labels, site, count):
    """Allocate disjoint class-balanced blocks to simulated sites."""
    blocks = []
    for label in range(11):
        candidates = np.flatnonzero(labels == label)
        block = candidates[site * count : (site + 1) * count]
        if len(block) != count:
            raise ValueError("Insufficient examples for this site")
        blocks.append(block)
    return np.concatenate(blocks)


def _loader(split, site, count, batch_size):
    """Read only the requested arrays from the official archive."""
    path = Path.home() / ".cache" / "monai-held-out" / "organamnist.npz"
    # MedMNIST's published MD5 for the original 28x28 OrganAMNIST archive.
    # Other resolution variants have different checksums.
    if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != (
        "68e3f8846a6bd62f0c9bf841c0d9eacc"
    ):
        raise ValueError("Check the OrganAMNIST download")
    with np.load(path) as archive:
        labels = archive[f"{split}_labels"].ravel()
        ids = indices(labels, site, count)
        images = archive[f"{split}_images"][ids]
    # Upsample the 28-pixel inputs for DenseNet's downsampling stages.
    x = torch.tensor(images).float().unsqueeze(1) / 255
    x = torch.nn.functional.interpolate(x, size=64, mode="bilinear")
    dataset = TensorDataset(x, torch.tensor(labels[ids]).long())
    return DataLoader(dataset, batch_size=batch_size, shuffle=split == "train")


def load_data(num_partitions, partition_id, batch_size):
    """Limit clients to three training and validation partitions."""
    if num_partitions != 3 or partition_id not in range(3):
        raise ValueError("Configure exactly three simulated SuperNodes")
    return (
        _loader("train", partition_id, 8, batch_size),
        _loader("val", partition_id, 2, batch_size),
    )


def held_out_loader(batch_size):
    """Represent a fourth site using the separate test split."""
    return _loader("test", 0, 6, batch_size)


def train_func(model, train_loader, epoch_num, device):
    """Return sample-weighted cross entropy."""
    model.to(device).train()
    # Each client training call starts fresh, so Adam moments reset between rounds.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    total = 0.0
    for _ in range(epoch_num):
        for x, y in train_loader:
            # Update the supplied model in place so the client can return its weights.
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
    return total / (epoch_num * len(train_loader.dataset))


@torch.inference_mode()
def test_func(model, loader, device):
    """Evaluate the same way for participating and held-out data."""
    model.to(device).eval()
    total = correct = 0
    for x, y in loader:
        logits = model(x.to(device))
        y = y.to(device)
        total += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
    return total / len(loader.dataset), correct / len(loader.dataset)
