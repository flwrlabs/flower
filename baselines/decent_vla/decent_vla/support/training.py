"""Policy-specific local training; Flower owns federation and server optimization."""

from __future__ import annotations

import os
import random
from collections.abc import Mapping

import numpy as np
import torch


def seed_training(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and torch, and set torch's determinism switches."""
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Set both ways: a long-lived worker may have run a deterministic run before.
    # The values for `deterministic=False` are PyTorch's defaults.
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = not deterministic


def dataloader_kwargs(data_cfg, device, **kwargs) -> dict:
    """Add the common worker and device settings used by VLA DataLoaders."""
    kwargs.update(num_workers=data_cfg.num_workers, pin_memory=device.type == "cuda")
    if data_cfg.num_workers > 0:
        extra = data_cfg.extra or {}
        if extra.get("dataloader_mp_context"):
            kwargs["multiprocessing_context"] = extra["dataloader_mp_context"]
        kwargs["prefetch_factor"] = int(extra.get("prefetch_factor", 1))
        kwargs["persistent_workers"] = bool(extra.get("persistent_workers", False))
    return kwargs


def cycle_loader(loader):
    """Re-create a DataLoader iterator every epoch; raise if an epoch is empty."""
    while True:
        empty = True
        for batch in loader:
            empty = False
            yield batch
        if empty:
            raise ValueError(
                "the training DataLoader yielded no batches; check the partition "
                "and batch settings"
            )


@torch.no_grad()
def _add_proximal_gradient(model, snapshot, proximal_mu, normalize) -> float:
    """Add the gradient of the FedProx term to `.grad` and return the term's value.

    The term is (mu / 2) * ||w - w_global||^2 over the shared parameters, so its
    gradient is mu * (w - w_global). Adding that directly, one parameter at a
    time, keeps a single difference tensor alive; taking it through autograd
    would hold a difference for every parameter until the backward pass.
    """
    shared = [
        (param, snapshot[name])
        for name, param in model.named_parameters()
        if param.requires_grad and name in snapshot
    ]
    count = sum(param.numel() for param, _ in shared)
    if not count:
        return 0.0
    coefficient = proximal_mu / count if normalize else proximal_mu
    squared_distance = torch.zeros((), dtype=torch.float64)
    for param, reference in shared:
        difference = param - reference.to(param)
        # pylint cannot see torch's C-implemented functions.
        norm = torch.linalg.vector_norm(  # pylint: disable=not-callable
            difference.float()
        )
        squared_distance = squared_distance.to(norm.device) + norm.double().square()
        if param.grad is None:
            param.grad = coefficient * difference
        else:
            param.grad.add_(difference, alpha=coefficient)
    return 0.5 * coefficient * float(squared_distance)


def _batch_size(batch: Mapping) -> int:
    """Return the number of samples in a batch.

    GR00T's collator nests the tensors under `inputs`; LeRobot and the mock
    return them at the top level.
    """
    inner = batch.get("inputs")
    tensors = inner if isinstance(inner, Mapping) else batch
    return next(
        (
            int(v.shape[0])
            for v in tensors.values()
            if isinstance(v, torch.Tensor) and v.ndim
        ),
        1,
    )


def train_steps(  # pylint: disable=too-many-positional-arguments
    backend,
    dataloader,
    optimizer,
    scheduler,
    global_state,
    steps,
    proximal_mu=0.0,
    normalize_proximal=True,
    grad_clip_norm=None,
):
    """Run `steps` local steps: forward, backward, clip, optimizer, scheduler.

    `proximal_mu` is the coefficient Flower's FedProx strategy sends with each
    round; when positive, the FedProx term (mu / 2) * ||w - w_global||^2 over the
    shared parameters is added to the loss, divided by their element count if
    `normalize_proximal`. The reference is the received wire-precision global
    state, not the server's unquantized copy.
    """
    snapshot = (
        {k: v.detach().clone() for k, v in global_state.items()} if proximal_mu else {}
    )
    loss_sum, samples = 0.0, 0
    for step in range(steps):
        try:
            batch = next(dataloader)
        except StopIteration as exc:
            raise ValueError(
                f"dataloader exhausted after {step} of {steps} planned steps"
            ) from exc
        loss = backend.compute_loss(batch)["loss"]
        loss.backward()
        proximal = (
            _add_proximal_gradient(
                backend.model, snapshot, proximal_mu, normalize_proximal
            )
            if snapshot
            else 0.0
        )
        if grad_clip_norm is not None and grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g["params"]], grad_clip_norm
            )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if scheduler is not None:
            scheduler.step()
        loss_sum += float(loss.detach()) + proximal
        samples += _batch_size(batch)
    frames = getattr(backend, "num_train_frames", lambda: None)()
    return loss_sum / steps, frames if frames is not None else samples
