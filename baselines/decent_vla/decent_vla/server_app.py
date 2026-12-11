"""ServerApp: federate the fine-tuning of a VLA policy with a Flower strategy."""

from __future__ import annotations

import dataclasses
import gc
import json
import uuid
from logging import INFO, WARNING
from pathlib import Path

import torch
from flwr.app import Array, ArrayRecord, Context, MetricRecord
from flwr.common.logger import log
from flwr.serverapp import Grid, ServerApp

from decent_vla.model import build_backend_factory, partition_for
from decent_vla.recipes import prepare_config, write_files
from decent_vla.strategy import make_strategy
from decent_vla.support.scope_manifest import write_scope_manifest
from decent_vla.support.training import seed_training
from decent_vla.utils import (
    changed_settings,
    latest_server_checkpoint,
    portable_identity,
    remove_server_checkpoints,
    run_identity,
)

# Local training of a 3B-parameter policy can take hours per round, far beyond
# the one-hour reply timeout Flower strategies default to.
DEFAULT_ROUND_TIMEOUT_S = 7 * 24 * 3600.0

app = ServerApp()


def _save(blob: dict, path: Path) -> None:
    """Write a checkpoint atomically, so a crash never leaves a partial file."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)
    # torch.save leaves its payload in a reference cycle until a full collection.
    gc.collect()


def _saved_round(path: Path) -> int:
    """Return the round a checkpoint holds, without loading its tensors."""
    blob = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return int(blob["round"])


@app.main()
def main(grid: Grid, context: Context) -> None:  # pylint: disable=too-many-statements
    """Run the strategy and write the run's manifests, curve and checkpoints."""
    # The run's files (run.yaml, the LeRobot training YAML) are written only
    # once this run may use the output folder, so that a rejected resume
    # leaves the earlier run's files in place.
    cfg, files = prepare_config(context.run_config)
    # `validate_run_config` rejects a run config without an `fl` block.
    assert cfg.fl is not None
    seed_training(cfg.seed, bool(cfg.backend.extra.get("deterministic", False)))
    out = Path(cfg.fl.output_dir)
    ckpts = out / "checkpoints"
    ckpts.mkdir(parents=True, exist_ok=True)
    # Relative paths depend on where the Flower process started, so say where files go.
    log(INFO, "Run %s writes to %s", cfg.name, out)
    factory, backend_cls = build_backend_factory(cfg, torch.device("cpu"))
    _, manifest = partition_for(cfg, backend_cls)

    # Start from the newest checkpoint of an interrupted run, or from the
    # pretrained policy's shared (federated) parameters.
    checkpoint = (
        latest_server_checkpoint(ckpts) if context.run_config["resume"] else None
    )
    start_round, optimizer_state, curve = 0, None, []
    identity = run_identity(cfg, manifest.assignment_hash(), files)
    if checkpoint:
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        # The output folder's name does not carry every setting, such as the
        # seed, so make sure this run continues the one that was checkpointed.
        changed = changed_settings(blob.get("identity", identity), identity)
        if changed:
            raise ValueError(
                f"{checkpoint} was written by a run with other settings "
                f"({', '.join(changed)}); use another output-dir, or resume=false "
                "to start again in this folder"
            )
        start_round = int(blob["round"]) + 1
        if start_round > cfg.fl.num_rounds:
            raise ValueError(
                f"{checkpoint} has completed {start_round} rounds, more than the "
                f"{cfg.fl.num_rounds} this run asks for; ask for at least "
                f"{start_round}, or use resume=false or another output-dir"
            )
        if start_round == cfg.fl.num_rounds:
            log(INFO, "%s has completed all %d rounds", checkpoint, start_round)
            # A crash between the last numbered checkpoint and its final copy
            # leaves the final one missing, or from an earlier, shorter run.
            final = ckpts / "server_round_final.pt"
            if not final.is_file() or _saved_round(final) != blob["round"]:
                _save(blob, final)
            return
        state, optimizer_state = blob["state"], blob.get("optimizer")
        run_token = blob.get("run_token")
        # Drop the container, so that `del state` below frees the loaded model.
        del blob
        write_files(files)
        curve_path = out / "training_curve.json"
        if curve_path.exists():
            curve = [
                m
                for m in json.loads(curve_path.read_text(encoding="utf-8"))
                if m["round"] < start_round
            ]
    else:
        # A run that starts again in a used folder replaces the earlier run:
        # left in place, its newest checkpoint is what a later resume would load.
        removed = remove_server_checkpoints(ckpts)
        if removed:
            log(WARNING, "Removed %d checkpoints of an earlier run in %s", removed, out)
        # Names this run's folder of client snapshots, apart from earlier runs'.
        run_token = uuid.uuid4().hex
        write_files(files)
        backend = factory()
        write_scope_manifest(out, cfg.backend, cfg.fl, backend)
        state = backend.get_state("shared")
        del backend
        gc.collect()
    # Written once the run is known to start or continue: the settings, and
    # which episodes each client trains on, which evaluation reads back.
    (out / "config.json").write_text(
        json.dumps(dataclasses.asdict(cfg), indent=2, default=str), encoding="utf-8"
    )
    manifest.write(out / "partition_manifest.json")
    # Evaluation compares the held-out task list it reads with this record.
    (out / "run_identity.json").write_text(
        json.dumps(identity, indent=2), encoding="utf-8"
    )
    arrays = ArrayRecord(
        {k: Array(v.detach().cpu().float().numpy()) for k, v in state.items()}
    )
    del state

    strategy = make_strategy(cfg, start_round)
    strategy.run_token = run_token or ""
    strategy.run_identity = json.dumps(portable_identity(identity))
    if checkpoint and cfg.fl.strategy.name == "fedadam":
        strategy.load_server_optimizer_state(optimizer_state)

    def record_round(server_round: int, arrays: ArrayRecord) -> MetricRecord | None:
        """Append the round to the training curve and checkpoint the global model."""
        if server_round == 0:  # Flower's evaluation of the initial model
            return None
        r = start_round + server_round - 1
        losses = dict(sorted(strategy.client_losses.items()))
        mean_loss = sum(losses.values()) / len(losses)
        curve.append(
            {
                "round": r,
                "client_losses": losses,
                "client_samples": dict(sorted(strategy.client_samples.items())),
                "mean_client_loss": mean_loss,
            }
        )
        tmp = out / "training_curve.json.tmp"
        tmp.write_text(json.dumps(curve, indent=2), encoding="utf-8")
        tmp.replace(out / "training_curve.json")

        assert cfg.fl is not None  # narrowed in `main`, not in this closure
        n = cfg.fl.save_every_n_rounds
        last = r + 1 == cfg.fl.num_rounds
        if (n and (r + 1) % n == 0) or last:
            blob = {
                "state": arrays.to_torch_state_dict(),
                "round": r,
                "optimizer": strategy.server_optimizer_state(),
                "identity": identity,
                "run_token": run_token,
            }
            _save(blob, ckpts / f"server_round_{r + 1:04d}.pt")
            strategy.checkpointed_round = r
            if last:
                _save(blob, ckpts / "server_round_final.pt")
        return MetricRecord({"mean_client_loss": mean_loss})

    # Flower calls `evaluate_fn` with the new global model after every round,
    # which is where a server-side hook for checkpoints belongs.
    strategy.start(
        grid=grid,
        initial_arrays=arrays,
        num_rounds=cfg.fl.num_rounds - start_round,
        timeout=cfg.fl.round_timeout_s or DEFAULT_ROUND_TIMEOUT_S,
        evaluate_fn=record_round,
    )
