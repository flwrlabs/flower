"""A client restored from its saved state must continue exactly like one that stayed in memory."""

from __future__ import annotations

import torch

from flowertune_vla.adapters._mock.backend import MockBackend
from flowertune_vla.config import BackendConfig, DataConfig, OptimConfig
from flowertune_vla.support.checkpoints import save_client_state
from flowertune_vla.support.client_state import build_client_state
from flowertune_vla.support.training import train_steps

STEPS = 5
OPTIM = OptimConfig(
    name="adamw", lr=1e-2, scheduler="cosine", warmup_steps=3, decay_steps=20
)
DATA = DataConfig(batch_size=8)


def _factory():
    return MockBackend.from_config(BackendConfig(name="mock"), torch.device("cpu"))


def _train_round(state):
    global_state = {
        k: v.detach().clone() for k, v in state.backend.get_state("shared").items()
    }
    train_steps(
        state.backend,
        state.dataloader,
        state.optimizer,
        state.scheduler,
        global_state,
        STEPS,
    )
    state.global_step += STEPS


def _build(start_round=0, client_ckpt_dir=None):
    return build_client_state(
        "c0",
        _factory,
        DATA,
        OPTIM,
        None,
        start_round=start_round,
        local_steps=STEPS,
        client_ckpt_dir=client_ckpt_dir,
    )


def test_restored_client_matches_a_client_kept_in_memory(tmp_path):
    kept = _build()
    _train_round(kept)
    save_client_state(tmp_path, kept, 0)
    # The mock's data iterator restarts with a new process; restart it here too,
    # so that only the optimizer and scheduler state can differ.
    kept.dataloader = kept.backend.build_dataloader(DATA, None)
    _train_round(kept)

    restored = _build(start_round=1, client_ckpt_dir=tmp_path)
    assert restored.global_step == STEPS
    _train_round(restored)

    for name, value in kept.backend.get_state("all").items():
        torch.testing.assert_close(
            restored.backend.get_state("all")[name], value, rtol=0, atol=0
        )


def test_client_without_saved_state_restarts_its_optimizer(tmp_path):
    kept = _build()
    _train_round(kept)
    weights = {k: v.detach().clone() for k, v in kept.backend.get_state("all").items()}
    kept.dataloader = kept.backend.build_dataloader(DATA, None)
    _train_round(kept)

    # Same weights and scheduler step, but new optimizer moments.
    cold = _build(start_round=1)
    cold.backend.set_state(weights, scope="all")
    _train_round(cold)

    assert cold.global_step == 2 * STEPS
    differences = [
        float((cold.backend.get_state("all")[name] - value).abs().max())
        for name, value in kept.backend.get_state("all").items()
    ]
    assert max(differences) > 0
