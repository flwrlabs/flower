"""Server checkpoint selection and optional client training-state persistence.

Client snapshots use ``fl.persist_client_state``.
They live at ``<output_dir>/client_states/<run token>/<cid>_round_NNNN.pt``,
where the server draws the run token when a run starts and keeps it when
the run resumes. RNG and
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
    checkpointed_round: int | None = None,
) -> Path:
    """Atomically save client weights, optimizer/scheduler state and global step.

    ``keep`` retains only the highest-round files for this client after a
    successful write; ``None`` keeps all checkpoints. ``checkpointed_round`` is
    the newest round the server has checkpointed, as the server reports it: the
    client's newest snapshot at or before that round is retained as well,
    because a resumed run restores it. It may be older than that round when
    the client did not reply in it.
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
        if checkpointed_round is not None:
            resumable = [p for r, p in saved if r <= checkpointed_round]
            retained.update(resumable[-1:])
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


def load_client_state(path: str | Path) -> dict:
    """Load a client checkpoint blob (contains non-tensor state -> not weights_only)."""
    return torch.load(path, map_location="cpu", weights_only=False)


def latest_server_checkpoint(ckpt_dir: Path) -> Path | None:
    """Return the numbered server checkpoint of the highest round, if any."""
    paths = [
        p
        for p in Path(ckpt_dir).glob("server_round_*.pt")
        if p.stem.rsplit("_", 1)[-1].isdigit()
    ]
    if not paths:
        return None
    return max(paths, key=lambda p: int(p.stem.rsplit("_", 1)[-1]))


def remove_server_checkpoints(ckpt_dir: str | Path) -> int:
    """Delete every server checkpoint, numbered and final; return their count."""
    stale = list(Path(ckpt_dir).glob("server_round_*.pt"))
    for path in stale:
        path.unlink(missing_ok=True)
    return len(stale)


def file_digest(path: str | None, staged: dict | None = None) -> str | None:
    """SHA-256 of a file's contents, or None when no file is named.

    A file in `staged` (path -> text, not yet written) is digested as staged.
    """
    if not path:
        return None
    if staged and Path(path) in staged:
        return hashlib.sha256(staged[Path(path)].encode()).hexdigest()
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_identity(
    cfg, partition_hash: str | None = None, staged: dict | None = None
) -> dict:
    """Return the settings that define what a run trains.

    A server checkpoint stores them, and a run resumes it only with the same
    ones. Settings that may change between the parts of one run are left out:
    the number of rounds, the checkpoint interval, timeouts and worker counts.
    `partition_hash` is the content hash of the run's partition manifest, which
    changes when the dataset's episodes do although its settings do not.
    `staged` holds files that the run will write but has not yet written.
    """
    raw = dataclasses.asdict(cfg)
    identity = {
        "seed": raw["seed"],
        "backend": raw["backend"],
        "data": {k: v for k, v in raw["data"].items() if k != "num_workers"},
        "fl": {
            k: raw["fl"][k]
            for k in (
                "strategy",
                "local_steps",
                "wire_dtype",
                "persist_client_state",
                "min_clients",
            )
        },
        "partition": partition_hash,
        # A file edited in place keeps its path, so compare what it holds.
        "files": {
            "data.held_out": file_digest(cfg.data.held_out, staged),
            "backend.extra.train_config_path": file_digest(
                (cfg.backend.extra or {}).get("train_config_path"), staged
            ),
            # A local model snapshot replaced in place keeps its path too.
            **_snapshot_fingerprints(raw["backend"], "backend."),
        },
    }
    # Plain JSON types compare equal after a save and load, tuples do not.
    return json.loads(json.dumps(identity, sort_keys=True, default=str))


def _snapshot_fingerprints(settings: dict, prefix: str) -> dict[str, str]:
    """Fingerprint every local model snapshot that `settings` names."""
    found = {}
    for key, value in settings.items():
        if isinstance(value, dict):
            found.update(_snapshot_fingerprints(value, f"{prefix}{key}."))
        elif key.endswith("pretrained_path") and _is_local_path(value):
            found[f"{prefix}{key}"] = local_fingerprint(value)
    return found


def check_checkpoint_identity(cfg, ckpt_path: str | Path, config_path: str) -> None:
    """Fail when a server checkpoint was trained with other settings than `cfg`.

    Evaluation and export take the run YAML and the checkpoint separately, so a
    YAML of another run of the same policy would load without an error. Paths
    and evaluation-only settings (`backend.extra.eval_*`) may differ, since a
    checkpoint may be evaluated on another machine or with other rollout
    settings. A local model snapshot is compared by its fingerprint (under
    `files`), a Hub model by its ID. A checkpoint without a recorded identity
    is not checked.
    """
    # Memory-map the file, so that reading the identity does not load the weights.
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    saved = blob.get("identity") if isinstance(blob, dict) else None
    del blob
    if not saved:
        return
    current = run_identity(cfg, saved.get("partition"))
    changed = changed_settings(_comparable(saved), _comparable(current))
    if changed:
        raise ValueError(
            f"{ckpt_path} was trained with other settings than {config_path} "
            f"({', '.join(changed)}); pass the run.yaml of the run that wrote it"
        )


def _comparable(identity):
    """Drop local paths and evaluation-only settings from a run identity."""
    if not isinstance(identity, dict):
        return identity
    return {
        key: _comparable(value)
        for key, value in identity.items()
        if not _is_local_path(value) and not key.startswith("eval_")
    }


def portable_identity(identity):
    """Strip a run identity of its absolute paths, so every site has the same one.

    Each site resolves data and file paths against its own work folder; the
    contents of the named files stay in the identity as digests, and the
    partition stands for the data. A local model snapshot is replaced by a
    fingerprint of its files, so two sites must hold the same model.
    """
    if not isinstance(identity, dict):
        return identity
    portable = {}
    for key, value in identity.items():
        if not _is_local_path(value):
            portable[key] = portable_identity(value)
        elif key.endswith("pretrained_path"):
            portable[key] = {"files": local_fingerprint(value)}
    return portable


_SMALL_FILE = 16 * 2**20
_SAMPLE = 4 * 2**20


def _file_fingerprint(path: Path) -> str:
    """Fingerprint the content of one file of a model snapshot.

    Files are hashed whole up to 16 MiB; larger ones by their size and their
    first and last 4 MiB, which tells weight revisions apart without reading
    gigabytes. A link is read through, so a Hugging Face cache snapshot and a
    plain copy of it get the same fingerprint.
    """
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        if size <= _SMALL_FILE:
            digest.update(f.read())
        else:
            digest.update(f.read(_SAMPLE))
            f.seek(-_SAMPLE, 2)
            digest.update(f.read(_SAMPLE))
    return digest.hexdigest()


def local_fingerprint(path: str) -> str:
    """Fingerprint of the files of a local model snapshot, the same on every site."""
    root = Path(path)
    if root.is_file():
        files = [(root.name, root)]
    elif root.is_dir():
        files = sorted(
            (str(p.relative_to(root)), p) for p in root.rglob("*") if p.is_file()
        )
    else:
        files = []
    entries = [(name, _file_fingerprint(p)) for name, p in files]
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def _is_local_path(value) -> bool:
    if isinstance(value, str):
        return Path(value).is_absolute()
    return isinstance(value, list) and bool(value) and all(map(_is_local_path, value))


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


def client_state_dir(output_dir: str | Path, run_token: str | None) -> Path:
    """Folder of the client snapshots of one run (see the module docstring)."""
    root = Path(output_dir) / "client_states"
    return root / run_token if run_token else root


def remove_other_runs(output_dir: str | Path, run_token: str, cid: str) -> int:
    """Delete this client's snapshots that belong to other runs; return how many."""
    root = Path(output_dir) / "client_states"
    stale = [
        path
        for pattern in (f"{cid}_round_*.pt", f"*/{cid}_round_*.pt")
        for path in root.glob(pattern)
        if path.parent.name != run_token
    ]
    for path in stale:
        path.unlink(missing_ok=True)
    return len(stale)


def _launch_marker(ckpt_dir: Path, cid: str) -> Path:
    return ckpt_dir / f"{cid}.launch"


def mark_launch(ckpt_dir: str | Path, cid: str, launch: str) -> None:
    """Record that this client's newest snapshots were written by `launch`.

    A launch is one `flwr run`; a resumed run is a new launch of the same run.
    """
    _launch_marker(Path(ckpt_dir), cid).write_text(launch, encoding="utf-8")


def discard_abandoned(
    ckpt_dir: str | Path, cid: str, launch: str, start_round: int
) -> int:
    """Delete snapshots that an earlier launch wrote at or after `start_round`.

    A launch that resumes from the checkpoint before `start_round` trains the
    rounds from `start_round` on again, and the snapshots an earlier launch
    wrote for them belong to a timeline the run abandoned. Run before a client
    restores its state; returns how many snapshots were deleted.
    """
    ckpt_dir = Path(ckpt_dir)
    marker = _launch_marker(ckpt_dir, cid)
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == launch:
        return 0
    abandoned = [p for r, p in client_checkpoints(ckpt_dir, cid) if r >= start_round]
    for path in abandoned:
        path.unlink(missing_ok=True)
    return len(abandoned)
