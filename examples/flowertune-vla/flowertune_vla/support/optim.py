"""Shared LR-schedule helpers for adapters.

`build_warmup_cosine` reproduces lerobot's schedule
(lerobot's `get_scheduler` with the cosine-decay-with-warmup
preset): linear warmup to the peak LR, cosine decay from the peak down
to a floor (`decay_lr`) over `decay_steps`, then constant at the floor.

It is expressed as a multiplicative `LambdaLR` factor on the optimizer's
base LR, so the optimizer's `lr` *is* the peak LR.

"""

from __future__ import annotations

import math

import torch


def _warmup_cosine_factor(
    step: int,
    warmup_steps: int,
    decay_steps: int,
    floor: float,
) -> float:
    """Multiplicative LR factor at `step` (0-based, incremented per optimizer step).

    * step < warmup_steps           -> linear ramp ``(step + 1) / warmup_steps``
    * warmup_steps <= step < decay  -> cosine from 1.0 down to ``floor``
    * step >= decay_steps           -> ``floor`` (constant)

    ``floor`` is ``decay_lr / peak_lr`` (0.0 to decay all the way to zero).
    """
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if step >= decay_steps or decay_steps <= warmup_steps:
        return floor
    progress = (step - warmup_steps) / (decay_steps - warmup_steps)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_warmup_cosine(
    optimizer: torch.optim.Optimizer,
    lr: float,
    warmup_steps: int,
    decay_steps: int,
    decay_lr: float | None = None,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Warmup + cosine-decay-to-floor scheduler (lerobot recipe parity).

    `lr` is the peak LR (must equal the optimizer's base lr); `decay_lr`
    is the constant floor reached at `decay_steps` (None -> decay to 0).
    `warmup_steps=0` skips the ramp (factor is 1.0 at step 0).
    """
    if lr <= 0:
        raise ValueError(f"peak lr must be positive, got {lr}")
    floor = 0.0 if decay_lr is None else decay_lr / lr

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _warmup_cosine_factor(
            step, warmup_steps, decay_steps, floor
        ),
    )


def build_optimizer(model, cfg):
    """Build the client optimizer and optional warmup-cosine scheduler."""
    optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    name = (cfg.name or "adamw").lower()
    if name not in optimizers:
        raise ValueError(f"Unknown optimizer name: {cfg.name!r}")
    optimizer = optimizers[name](
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        betas=tuple(cfg.betas),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
    )
    # A misspelled name must not train at the peak learning rate throughout.
    if cfg.scheduler not in (None, "cosine"):
        raise ValueError(f"Unknown scheduler name: {cfg.scheduler!r}")
    scheduler = (
        build_warmup_cosine(
            optimizer, cfg.lr, cfg.warmup_steps, cfg.decay_steps, cfg.decay_lr
        )
        if cfg.scheduler == "cosine"
        else None
    )
    return optimizer, scheduler
