"""swarmsense: A Flower Baseline.

Node model from Section III of the SwarmSense-DNN paper: residual Conv1D +
BatchNorm blocks (Eq. 5) followed by multi-head self-attention (Eqs. 7-9).
"""

import torch
import torch.nn.functional as F
from torch import nn


class SwarmSenseNode(nn.Module):
    """Per-node anomaly detector that outputs one logit per flow record."""

    def __init__(self, channels: int = 32, heads: int = 8, blocks: int = 2) -> None:
        super().__init__()
        # Strided stem turns the feature vector into a short 1-D sequence.
        self.stem = nn.Conv1d(1, channels, 5, stride=4, padding=2)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(channels, channels, 3, padding=1),
                    nn.BatchNorm1d(channels),
                )
                for _ in range(blocks)
            ]
        )
        self.att = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.head = nn.Sequential(nn.Linear(channels, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one logit per sample (1 = attack)."""
        h = self.stem(x.unsqueeze(1))
        # Residual convolution blocks (Eq. 5).
        for block in self.blocks:
            h = F.relu(block(h)) + h
        # Self-attention over the sequence positions (Eqs. 7-9).
        h = h.transpose(1, 2)
        a, _ = self.att(h, h, h)
        h = h + a
        return self.head(h.mean(1)).squeeze(-1)


def train(
    net: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    seed: int,
) -> float:
    """Train locally with AdamW and return the mean training loss.

    `seed` fixes the minibatch order, so runs are reproducible in any worker.
    """
    net.to(device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)
    total, batches = 0.0, 0
    for _ in range(epochs):
        perm = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), batch_size):
            idx = perm[i : i + batch_size]
            # BatchNorm needs at least two samples per batch.
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                net(x[idx].to(device)), y[idx].to(device)
            )
            loss.backward()
            opt.step()
            total += loss.item()
            batches += 1
    return total / max(batches, 1)


def test(
    net: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device
) -> tuple[float, dict[str, float]]:
    """Return the loss and accuracy, precision, recall and F1 on (x, y)."""
    net.to(device).eval()
    logits_list = []
    with torch.no_grad():
        for i in range(0, len(y), 4096):
            logits_list.append(net(x[i : i + 4096].to(device)).cpu())
    logits = torch.cat(logits_list)
    loss = F.binary_cross_entropy_with_logits(logits, y).item()
    pred, true = torch.sigmoid(logits) > 0.5, y > 0.5
    tp = (pred & true).sum().item()
    fp = (pred & ~true).sum().item()
    fn = (~pred & true).sum().item()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return loss, {
        "accuracy": (pred == true).float().mean().item(),
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / max(prec + rec, 1e-9),
    }
