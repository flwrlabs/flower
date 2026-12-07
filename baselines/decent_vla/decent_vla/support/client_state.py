"""Per-client state that survives FL rounds.

Created once per client; the optimizer (with its Adam moments), the
scheduler (advancing on the cumulative global step), and the cycling dataloader
remain alive across rounds to preserve local training continuity.

When ``client_ckpt_dir`` is supplied (opt-in ``fl.persist_client_state``),
``build_client_state`` restores a previously-saved client checkpoint instead
of cold-building — the resume counterpart to the server's checkpoint resume.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

# `decent_vla.utils` is looked up when a state is restored, so that a patched
# `load_client_state` (as in the client tests) takes effect.
# pylint: disable=import-outside-toplevel


@dataclass
class ClientState:
    """A client's backend, optimizer, scheduler and dataloader between rounds."""

    client_id: str
    backend: Any
    optimizer: Any
    scheduler: object | None
    dataloader: Iterator
    global_step: int = 0


def fast_forward_scheduler(scheduler: object | None, n_steps: int) -> None:
    """Advance a (stateless, step-based) torch scheduler by n_steps."""
    if scheduler is None or not hasattr(scheduler, "step"):
        return
    for _ in range(n_steps):
        scheduler.step()


def _move_optimizer_state_to_param_device(optimizer) -> None:
    """After loading an optimizer state_dict (saved on CPU), move per-param
    state tensors (Adam m/v) onto each param's current device. No-op on CPU."""
    for group in optimizer.param_groups:
        for p in group["params"]:
            st = optimizer.state.get(p)
            if not st:
                continue
            for k, v in st.items():
                if isinstance(v, torch.Tensor):
                    st[k] = v.to(p.device)


def build_client_state(  # pylint: disable=too-many-positional-arguments
    client_id: str,
    backend_factory,
    data_cfg,
    optim_cfg,
    partition_indices: list[int],
    start_round: int = 0,
    local_steps: int = 0,
    client_ckpt_dir: str | Path | None = None,
) -> ClientState:
    """Build a client's training state, restoring its newest saved snapshot.

    The scheduler is fast-forwarded to ``start_round * local_steps``. With
    ``client_ckpt_dir``, the newest client snapshot from a round before
    ``start_round`` replaces the weights, optimizer, scheduler and step count.
    """
    backend = backend_factory()
    dataloader = backend.build_dataloader(data_cfg, partition_indices)
    optimizer, scheduler = backend.build_optimizer(optim_cfg)
    start_step = start_round * local_steps
    fast_forward_scheduler(scheduler, start_step)
    global_step = start_step

    # Opt-in warm resume: restore the NEWEST client checkpoint from a round
    # BEFORE this run's start_round. Blobs at rounds >= start_round (a crash
    # landed between client-save(r) and server-save(r)) are skipped — but we
    # fall back to older eligible blobs rather than giving up: silently
    # cold-resetting wipes every personal parameter on personalization arms.
    if client_ckpt_dir is not None:
        from decent_vla.utils import client_checkpoints, load_client_state

        for blob_round, path in reversed(
            client_checkpoints(client_ckpt_dir, client_id)
        ):
            if blob_round >= start_round:
                continue
            blob = load_client_state(path)
            backend.set_state(blob["weights"], scope="all")
            optimizer.load_state_dict(blob["optimizer"])
            _move_optimizer_state_to_param_device(optimizer)
            if scheduler is not None and blob.get("scheduler") is not None:
                scheduler.load_state_dict(blob["scheduler"])
            global_step = int(blob["global_step"])
            break

    return ClientState(
        client_id=client_id,
        backend=backend,
        optimizer=optimizer,
        scheduler=scheduler,
        dataloader=dataloader,
        global_step=global_step,
    )
