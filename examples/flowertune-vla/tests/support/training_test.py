"""cycle_loader must raise on a loader with no batches, and train_steps must apply the FedProx term."""

from __future__ import annotations

import pytest
import torch

from flowertune_vla.adapters._mock.backend import MockBackend
from flowertune_vla.config import BackendConfig, DataConfig, OptimConfig
from flowertune_vla.support.training import cycle_loader, train_steps


class _EmptyLoader:
    """A loader with no batches. It fails on a second epoch, so that a regression fails instead of hanging the test."""

    def __init__(self):
        self.epochs = 0

    def __iter__(self):
        self.epochs += 1
        assert (
            self.epochs == 1
        ), "cycle_loader restarted a loader that yields no batches"
        return iter(())


def test_loader_without_batches_raises():
    with pytest.raises(ValueError, match="yielded no batches"):
        next(cycle_loader(_EmptyLoader()))


def test_loader_with_batches_restarts_at_each_epoch():
    loader = cycle_loader([1, 2])

    assert [next(loader) for _ in range(5)] == [1, 2, 1, 2, 1]


def _distance_after_training(proximal_mu):
    """Train the CPU mock for a few steps and return how far it moved from the global state."""
    torch.manual_seed(0)
    backend = MockBackend.from_config(BackendConfig(name="mock"), torch.device("cpu"))
    optimizer, scheduler = backend.build_optimizer(OptimConfig(name="adamw", lr=1e-2))
    global_state = {
        k: v.detach().clone() for k, v in backend.get_state("shared").items()
    }
    train_steps(
        backend,
        backend.build_dataloader(DataConfig(batch_size=8), None),
        optimizer,
        scheduler,
        global_state,
        steps=20,
        proximal_mu=proximal_mu,
        normalize_proximal=False,
    )
    return sum(
        float((v - global_state[k]).pow(2).sum())
        for k, v in backend.get_state("shared").items()
    )


def test_proximal_term_keeps_the_model_closer_to_the_global_state():
    assert _distance_after_training(proximal_mu=10.0) < _distance_after_training(
        proximal_mu=0.0
    )
