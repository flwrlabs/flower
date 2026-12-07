"""Server checkpoint selection and optional client training-state persistence.

Client snapshots use ``fl.persist_client_state`` and ``fl.save_every_n_rounds``.
They live at ``<output_dir>/client_states/<cid>_round_NNNN.pt``. RNG and
data-iterator progress are not included, so this is not complete swap state.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import re
from pathlib import Path

import torch

_CLIENT_CKPT_GLOB = "{cid}_round_*.pt"


def _round_re(cid: str) -> re.Pattern[str]:
    return re.compile(rf"^{re.escape(cid)}_round_(\d+)\.pt$")


def save_client_state(
    ckpt_dir: str | Path,
    state,
    round_idx: int,
    keep: int | None = None,
    server_every: int | None = None,
    resumed_from: int | None = None,
) -> Path:
    """Atomically save client weights, optimizer/scheduler state and global step.

    ``keep`` retains only the highest-round files for this client after a
    successful write; ``None`` keeps all checkpoints. ``server_every`` is the
    server's checkpoint interval: the snapshot of the newest round the server
    has checkpointed is retained as well, because a resumed run continues from
    that round and restores the client state saved in it. ``resumed_from`` is
    the round of the server checkpoint this run resumed from: its snapshot is
    retained too, because the interval may have changed since it was written.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sched = getattr(state, "scheduler", None)
    blob = {
        "client_id": state.client_id,
        "round": round_idx,
        "global_step": state.global_step,
        "weights": state.backend.get_state("all"),
        "optimizer": state.optimizer.state_dict(),
        "scheduler": (
            sched.state_dict()
            if (sched is not None and hasattr(sched, "state_dict"))
            else None
        ),
    }
    path = ckpt_dir / f"{state.client_id}_round_{round_idx:04d}.pt"
    tmp = path.with_name(path.name + ".tmp")
    torch.save(blob, tmp)
    tmp.rename(path)
    # torch.save leaves its payload in a reference cycle; without a collection
    # the copied weights stay on the GPU into the next round.
    del blob
    gc.collect()
    # A snapshot of a later round was written before the run was resumed from an
    # earlier server checkpoint. It can never be restored, and it would outrank
    # the snapshots of the resumed rounds below.
    for later_round, later in client_checkpoints(ckpt_dir, state.client_id):
        if later_round > round_idx:
            later.unlink(missing_ok=True)
    if keep is not None and keep > 0:
        saved = client_checkpoints(ckpt_dir, state.client_id)
        retained = {p for _, p in saved[-keep:]}
        if server_every:
            # The server checkpoints a round after its clients saved it, so the
            # newest round known to be checkpointed is one before this round.
            checkpointed = [
                p for r, p in saved if r < round_idx and (r + 1) % server_every == 0
            ]
            retained.update(checkpointed[-1:])
        retained.update(p for r, p in saved if r == resumed_from)
        for _, old in saved:
            if old not in retained:
                old.unlink(missing_ok=True)
    return path


def client_checkpoints(ckpt_dir: str | Path, cid: str) -> list[tuple[int, Path]]:
    """All ``<cid>_round_NNNN.pt`` files, sorted by round ascending."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return []
    rx = _round_re(cid)
    out: list[tuple[int, Path]] = []
    for p in ckpt_dir.glob(_CLIENT_CKPT_GLOB.format(cid=cid)):
        m = rx.match(p.name)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def remove_client_checkpoints(ckpt_dir: str | Path, cid: str) -> int:
    """Delete every snapshot of a client and return how many there were."""
    stale = client_checkpoints(ckpt_dir, cid)
    for _, path in stale:
        path.unlink(missing_ok=True)
    return len(stale)


def load_client_state(path: str | Path) -> dict:
    """Load a client checkpoint blob (contains non-tensor state -> not weights_only)."""
    return torch.load(path, map_location="cpu", weights_only=False)


def latest_server_checkpoint(ckpt_dir: Path) -> Path | None:
    paths = [
        p
        for p in Path(ckpt_dir).glob("server_round_*.pt")
        if p.stem.rsplit("_", 1)[-1].isdigit()
    ]
    return max(paths, key=lambda p: int(p.stem.rsplit("_", 1)[-1]), default=None)


def remove_server_checkpoints(ckpt_dir: str | Path) -> int:
    """Delete every server checkpoint, numbered and final; return how many there were."""
    stale = list(Path(ckpt_dir).glob("server_round_*.pt"))
    for path in stale:
        path.unlink(missing_ok=True)
    return len(stale)


def _file_digest(path: str | None) -> str | None:
    """SHA-256 of a file's contents, or None when no file is named."""
    if not path:
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_identity(cfg) -> dict:
    """The settings that define what a run trains.

    A server checkpoint stores them, and a run resumes it only with the same
    ones. Settings that may change between the parts of one run are left out:
    the number of rounds, the checkpoint interval, timeouts and worker counts.
    """
    raw = dataclasses.asdict(cfg)
    identity = {
        "seed": raw["seed"],
        "backend": raw["backend"],
        "data": {k: v for k, v in raw["data"].items() if k != "num_workers"},
        "fl": {k: raw["fl"][k] for k in ("strategy", "local_steps", "wire_dtype")},
        # A file edited in place keeps its path, so compare what it holds.
        "files": {
            "data.held_out": _file_digest(cfg.data.held_out),
            "backend.extra.train_config_path": _file_digest(
                (cfg.backend.extra or {}).get("train_config_path")
            ),
        },
    }
    # Plain JSON types compare equal after a save and load, tuples do not.
    return json.loads(json.dumps(identity, sort_keys=True, default=str))


def changed_settings(saved, current, prefix: str = "") -> list[str]:
    """Dotted names of the settings that differ between two run identities."""
    if isinstance(saved, dict) and isinstance(current, dict):
        return [
            name
            for key in sorted(set(saved) | set(current))
            for name in changed_settings(
                saved.get(key), current.get(key), f"{prefix}{key}."
            )
        ]
    return [] if saved == current else [prefix.rstrip(".")]
