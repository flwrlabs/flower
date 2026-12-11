"""Tests of cycle_loader and of the FedProx term in train_steps.

cycle_loader must raise on a loader with no batches, and train_steps must apply
the FedProx term.
"""

from __future__ import annotations

import pytest
import torch

from decent_vla.adapters._mock.backend import MockBackend
from decent_vla.config import BackendConfig, DataConfig, OptimConfig
from decent_vla.support.training import (
    _batch_size,
    cycle_loader,
    seed_training,
    train_steps,
)


class _EmptyLoader:
    """A loader with no batches.

    It fails on a second epoch, so that a regression fails instead of hanging the
    test.
    """

    def __init__(self):
        self.epochs = 0

    def __iter__(self):
        self.epochs += 1
        assert (
            self.epochs == 1
        ), "cycle_loader restarted a loader that yields no batches"
        return iter(())


def test_loader_without_batches_raises():
    """Check that cycle_loader raises on a loader with no batches."""
    with pytest.raises(ValueError, match="yielded no batches"):
        next(cycle_loader(_EmptyLoader()))


def test_loader_with_batches_restarts_at_each_epoch():
    """Check that cycle_loader restarts the loader at each epoch."""
    loader = cycle_loader([1, 2])

    assert [next(loader) for _ in range(5)] == [1, 2, 1, 2, 1]


def _distance_after_training(proximal_mu):
    """Train the CPU mock for a few steps; return its distance from the global state."""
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
    """Check that the FedProx term keeps the model near the global state."""
    assert _distance_after_training(proximal_mu=10.0) < _distance_after_training(
        proximal_mu=0.0
    )


def _mock():
    torch.manual_seed(0)
    backend = MockBackend.from_config(BackendConfig(name="mock"), torch.device("cpu"))
    optimizer, scheduler = backend.build_optimizer(OptimConfig(name="adamw", lr=1e-2))
    return backend, optimizer, scheduler


@pytest.mark.parametrize("normalize", [True, False])
def test_proximal_gradient_equals_the_gradient_of_the_proximal_loss(normalize):
    """Check train_steps' mu * (w - w_global) against autograd on the loss."""
    mu, steps = 0.5, 5
    backend, optimizer, scheduler = _mock()
    global_state = {
        k: v.detach().clone() + 0.1 for k, v in backend.get_state("shared").items()
    }
    loss, _ = train_steps(
        backend,
        backend.build_dataloader(DataConfig(batch_size=8), None),
        optimizer,
        scheduler,
        global_state,
        steps=steps,
        proximal_mu=mu,
        normalize_proximal=normalize,
    )

    reference, optimizer, _ = _mock()
    loader = reference.build_dataloader(DataConfig(batch_size=8), None)
    shared = [
        (p, global_state[n])
        for n, p in reference.model.named_parameters()
        if p.requires_grad and n in global_state
    ]
    assert shared
    count = sum(p.numel() for p, _ in shared)
    reference_loss = 0.0
    for _ in range(steps):
        term = sum((p - g).pow(2).sum() for p, g in shared)
        total = reference.compute_loss(next(loader))["loss"] + 0.5 * mu * (
            term / count if normalize else term
        )
        total.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        reference_loss += float(total.detach()) / steps

    assert loss == pytest.approx(reference_loss, rel=1e-6)
    for name, value in reference.get_state("shared").items():
        torch.testing.assert_close(
            backend.get_state("shared")[name], value, rtol=1e-6, atol=1e-7
        )


def test_unknown_scheduler_name_is_rejected():
    """Read as "no scheduler", it would train at the peak learning rate throughout."""
    backend = MockBackend.from_config(BackendConfig(name="mock"), torch.device("cpu"))

    with pytest.raises(ValueError, match="Unknown scheduler name: 'cosnie'"):
        backend.build_optimizer(OptimConfig(name="adamw", scheduler="cosnie"))


def test_deterministic_mode_is_switched_off_for_a_later_run():
    """A long-lived worker may serve a deterministic run and then another."""
    try:
        seed_training(0, deterministic=True)
        assert torch.are_deterministic_algorithms_enabled()

        seed_training(0, deterministic=False)

        assert not torch.are_deterministic_algorithms_enabled()
        assert not torch.backends.cudnn.deterministic
        assert torch.backends.cudnn.allow_tf32
    finally:
        torch.use_deterministic_algorithms(False)


def test_samples_of_a_groot_batch_are_counted_inside_its_inputs():
    """GR00T's collator nests the tensors under `inputs`; others do not."""
    nested = {"inputs": {"state": torch.zeros(16, 8), "lang": "pick"}}
    flat = {"observation.state": torch.zeros(32, 8), "task": ["pick"] * 32}

    assert _batch_size(nested) == 16
    assert _batch_size(flat) == 32
