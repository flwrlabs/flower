"""ClientApp: fine-tune the policy on one site's demonstrations for a round."""

from __future__ import annotations

import gc
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch
from flwr.app import Array, ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

from decent_vla.model import build_backend_factory, partition_for, resolve_device
from decent_vla.recipes import load_config
from decent_vla.support import wire
from decent_vla.support.client_state import (
    ClientState,
    build_client_state,
    fast_forward_scheduler,
)
from decent_vla.support.training import seed_training, train_steps
from decent_vla.utils import (
    changed_settings,
    client_state_dir,
    discard_abandoned,
    mark_launch,
    portable_identity,
    remove_other_runs,
    run_identity,
    save_client_state,
)

app = ClientApp()

# The one client this process keeps loaded. Flower may run a client in a new
# process each round (always in deployment, and whenever the simulation hands
# it to another worker), so a loaded policy is reused only if the same client
# comes back to the same process in the same Flower run.
_resident: tuple[tuple[int, str], ClientState] | None = None


def _client_state(  # pylint: disable=too-many-positional-arguments
    cfg, run_id: int, cid: str, round_idx: int, states: Path, server_identity: str
) -> ClientState:
    """Return the client's policy, optimizer, scheduler and data iterator."""
    global _resident  # pylint: disable=global-statement
    # A process can outlive a run, and a later run may write to the same output
    # folder; its clients must not inherit this one's optimizer state.
    key = (run_id, cid)
    # The simulation may have run this client's last round on another worker,
    # which leaves this copy a round behind the saved state: reuse it only if
    # it has trained every round before this one.
    current = round_idx * cfg.fl.local_steps
    if (
        _resident is not None
        and _resident[0] == key
        and _resident[1].global_step == current
    ):
        return _resident[1]
    # Free the previous client's policy before loading this one on the same GPU.
    _resident = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Seed with the round as well: the shuffle and the noise sampling follow
    # the global seed, so a process started in a later round would otherwise
    # train on the batches of round 0 again.
    deterministic = bool(cfg.backend.extra.get("deterministic", False))
    seed_training(cfg.seed + round_idx, deterministic)
    factory, backend_cls = build_backend_factory(cfg, resolve_device(cfg.device))
    chunks, manifest = partition_for(cfg, backend_cls)
    # A site whose run YAML, training YAML, dataset copy or held-out list
    # differs from the server's would train another experiment, or another
    # partition than the server's manifest describes.
    if server_identity:
        mine = portable_identity(run_identity(cfg, manifest.assignment_hash()))
        changed = changed_settings(json.loads(server_identity), mine)
        if changed:
            raise ValueError(
                f"client {cid} differs from the server in {', '.join(changed)}; "
                "this site's run configuration and data must match the server's"
            )
    # With saved client state the optimizer and scheduler continue from the
    # client's previous round; without it they restart, and only the
    # scheduler is moved to the round's step.
    state = build_client_state(
        cid,
        factory,
        cfg.data,
        cfg.backend.optim,
        chunks[int(cid[1:])],
        start_round=round_idx,
        local_steps=cfg.fl.local_steps,
        client_ckpt_dir=states if cfg.fl.persist_client_state else None,
    )
    _resident = (key, state)
    return state


@app.train()
def train(msg: Message, context: Context) -> Message:
    """Train on this client's partition and reply with the parameter delta."""
    cfg = load_config(context.run_config)
    # `validate_run_config` rejects a run config without an `fl` block.
    assert cfg.fl is not None
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])
    if num_partitions != cfg.data.num_clients:
        raise ValueError(
            f"the federation has {num_partitions} SuperNodes but the run is "
            f"configured for {cfg.data.num_clients} clients; set num-clients "
            "or the number of SuperNodes so that they match"
        )
    # A negative id would index a partition from the end, under another name.
    if not 0 <= partition_id < num_partitions:
        raise ValueError(
            f"partition-id={partition_id} is outside 0..{num_partitions - 1}"
        )
    cid = f"c{partition_id}"
    # The server sends scalar config entries only.
    config = cast(Mapping[str, Any], msg.content["config"])
    # Zero-based round of the whole run; Flower restarts its count on resume.
    r = int(config["start-round"]) + int(config["server-round"]) - 1

    # Decode the global model one tensor at a time and drop each serialized
    # array, so that the message and its decoded copy are never both whole.
    arrays = cast(ArrayRecord, msg.content["arrays"])
    global_state = {
        name: torch.from_numpy(arrays.pop(name).numpy()) for name in list(arrays)
    }
    # Each run keeps its client snapshots in its own folder, so a client never
    # restores the state of an earlier run in the same output folder.
    run_token = str(config["run-token"])
    states = client_state_dir(cfg.fl.output_dir, run_token)
    # A resumed launch trains its rounds from `start-round` again; snapshots
    # of those rounds from an earlier launch must not be restored, also when
    # this client first takes part some rounds later.
    launch = str(context.run_id)
    if cfg.fl.persist_client_state:
        discard_abandoned(states, cid, launch, int(config["start-round"]))
    state = _client_state(
        cfg, context.run_id, cid, r, states, str(config["run-identity"])
    )
    # Keep the learning-rate schedule on the run's step count if rounds were missed.
    expected_step = r * cfg.fl.local_steps
    if state.global_step < expected_step:
        fast_forward_scheduler(state.scheduler, expected_step - state.global_step)
        state.global_step = expected_step
    state.backend.set_state(global_state, scope="shared")

    loss, samples = train_steps(
        state.backend,
        state.dataloader,
        state.optimizer,
        state.scheduler,
        global_state,
        cfg.fl.local_steps,
        proximal_mu=float(config.get("proximal-mu", 0.0)),
        normalize_proximal=bool(cfg.fl.strategy.extra.get("normalize", True)),
        grad_clip_norm=cfg.backend.optim.grad_clip_norm,
    )
    state.global_step += cfg.fl.local_steps

    # Reply with the change to the shared parameters, cast to wire precision.
    _, delta_dtype = wire.resolve(cfg.fl.wire_dtype)
    delta = {}
    for name, value in state.backend.get_state("shared").items():
        diff = value.detach() - global_state[name].to(value.device)
        delta[name] = Array(wire.cast(diff, delta_dtype).cpu().numpy())
    del global_state

    if cfg.fl.persist_client_state:
        save_client_state(
            states,
            state,
            r,
            cfg.fl.client_state_keep,
            checkpointed_round=int(config["checkpointed-round"]),
        )
        mark_launch(states, cid, launch)
        if run_token:
            remove_other_runs(cfg.fl.output_dir, run_token, cid)

    # The aggregation weight is the number of samples trained on this round,
    # or the partition's frame count when the backend reports it; clients with
    # equal local steps and batch sizes therefore get equal weight.
    metrics = MetricRecord(
        {"loss": loss, "num-examples": samples, "partition-id": partition_id}
    )
    content = RecordDict({"arrays": ArrayRecord(delta), "metrics": metrics})
    return Message(content=content, reply_to=msg)
