"""Personalized eval for partial-federation (personalization) arms.

For a run trained with ``backend.shared_params`` (axis 2), the deployed
per-client model is the FINAL server shared subset overlaid on that client's
own persisted full state (its personal params, from
``client_states/<run token>/<cid>_round_NNNN.pt``). Each client is evaluated on its OWN
tasks (from ``partition_manifest.json``); pooling the per-client results gives
the "personalized" success rate. The generic eval (server shared + pretrained
rest, all tasks) stays in ``eval_runner.run_eval``.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import logging
from pathlib import Path
from typing import Any

import torch

from decent_vla import libero
from decent_vla.dataset import PartitionManifest, normalize_task_name
from decent_vla.libero import LIBEROBenchmark
from decent_vla.model import resolve_device
from decent_vla.support.eval_runner import (
    _checkpoint_identity,
    _eval_config_hash,
    apply_action_horizon,
)
from decent_vla.utils import (
    client_checkpoints,
    client_state_dir,
    latest_server_checkpoint,
)

logger = logging.getLogger(__name__)


def assemble_personalized_state(
    backend: Any,
    client_weights: dict[str, torch.Tensor],
    server_shared: dict[str, torch.Tensor],
) -> None:
    """Load a client's deployed model: its full local state, then the final
    server aggregate over the shared subset.

    Fails loudly if the server blob carries keys outside the backend's shared
    scope — that means the eval config's ``shared_params`` don't match the
    training run, and proceeding would overwrite personal params.
    """
    shared_keys = set(backend.get_state("shared"))
    spill = set(server_shared) - shared_keys
    if spill:
        raise ValueError(
            f"server checkpoint has {len(spill)} key(s) outside the backend's "
            f"shared scope (e.g. {sorted(spill)[:3]}); eval config's "
            "backend.shared_params likely does not match the training run."
        )
    backend.set_state(client_weights, scope="all")
    backend.set_state(server_shared, scope="shared")


def pool_client_results(per_client: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Pool per-client episode counts into the personalized aggregate."""
    n_eps = sum(c["n_episodes"] for c in per_client.values())
    n_succ = sum(c["n_success"] for c in per_client.values())
    return {
        "n_episodes": n_eps,
        "n_success": n_succ,
        "success_rate": (n_succ / n_eps) if n_eps else 0.0,
    }


def _client_task_filter(
    names: list[str], name_maps: dict[str, dict[int, str]], suites=None
) -> dict[str, list[int]]:
    """Locate each manifest task name in exactly one suite → {suite: [ids]}.

    `name_maps` covers every suite of the benchmark; tasks of suites outside
    `suites` (all when None) are left out, so a run can be evaluated on part
    of the suites it trained on.
    """
    out: dict[str, list[int]] = {}
    for n in names:
        hits = [
            (suite, tid)
            for suite, tasks in name_maps.items()
            for tid, lang in tasks.items()
            if normalize_task_name(lang) == normalize_task_name(n)
        ]
        if not hits:
            raise ValueError(
                f"manifest task {n!r} not found in any eval suite "
                f"({sorted(name_maps)}); dataset/benchmark task naming mismatch."
            )
        if len(hits) > 1:
            raise ValueError(f"manifest task {n!r} is ambiguous across suites: {hits}")
        suite, tid = hits[0]
        if suites is not None and suite not in suites:
            continue
        out.setdefault(suite, []).append(tid)
    return {s: sorted(ids) for s, ids in out.items()}


def run_personalized_eval(  # pylint: disable=too-many-locals,too-many-statements
    cfg: Any,
    backend_factory: Any,
    run_dir: str | Path,
    eval_dir: str | Path,
    ckpt_path: str | Path | None = None,
) -> Path:
    """Evaluate every client's personalized model on its OWN tasks.

    Reads the training run's artifacts from ``run_dir`` (partition manifest,
    server checkpoint, per-client states) and writes per-client JSONs
    plus the pooled ``personalized_results.json`` under ``eval_dir``.
    The server checkpoint is ``ckpt_path`` when given (a ``server_round_*.pt``
    blob), else ``server_round_final.pt``, else the latest periodic one; each
    client's state is its newest one saved at or before that round.
    Per-client results are provenance-cached like the generic eval: a crashed
    eval re-runs only the missing clients.
    """
    run_dir = Path(run_dir)
    eval_dir = Path(eval_dir)
    manifest = PartitionManifest.read(run_dir / "partition_manifest.json")
    ckpt_dir = run_dir / "checkpoints"
    server_blob = None
    server_ckpt: Path | None
    if ckpt_path is not None:
        server_ckpt = Path(ckpt_path)
        if not server_ckpt.exists():
            raise FileNotFoundError(f"eval checkpoint {server_ckpt} does not exist")
    else:
        # The final blob, unless a later periodic checkpoint exists (a resumed run
        # that stopped before finishing leaves the previous run's final blob behind).
        server_ckpt = latest_server_checkpoint(ckpt_dir)
        final = ckpt_dir / "server_round_final.pt"
        if final.exists():
            final_blob = torch.load(final, map_location="cpu", weights_only=True)
            periodic_round = (
                int(server_ckpt.stem.rsplit("_", 1)[1]) - 1 if server_ckpt else -1
            )
            if int(final_blob["round"]) >= periodic_round:
                server_ckpt, server_blob = final, final_blob
            del final_blob
        if server_ckpt is None:
            raise FileNotFoundError(f"no server_round_*.pt under {ckpt_dir}")
    if server_blob is None:
        server_blob = torch.load(server_ckpt, map_location="cpu", weights_only=True)
    if not (
        isinstance(server_blob, dict)
        and "state" in server_blob
        and "round" in server_blob
    ):
        raise ValueError(
            f"{server_ckpt} is not a server_round_*.pt checkpoint ('state' and "
            "'round'); personalized eval pairs it with each client's newest state "
            "up to that round."
        )
    server_shared = server_blob["state"]
    server_round = int(server_blob["round"])
    # The client snapshots of the run that wrote this server checkpoint.
    states = client_state_dir(run_dir, server_blob.get("run_token"))
    server_size, server_mtime_ns = _checkpoint_identity(server_ckpt)
    eval_config_hash = _eval_config_hash(cfg)

    base_bench = LIBEROBenchmark.from_config(cfg.eval.benchmark)
    if not hasattr(base_bench, "task_names"):
        raise TypeError(
            f"benchmark {base_bench.name!r} has no task_names() accessor; "
            "personalized eval needs it to map manifest tasks onto task ids."
        )
    # Every suite, so that a client's tasks in a suite left out of this
    # evaluation are recognised and skipped rather than reported missing.
    name_maps = {s: base_bench.task_names(s) for s in libero.KNOWN_SUITES}
    requested = {libero.canonical_suite(s) for s in cfg.eval.benchmark.suites}

    clients_dir = eval_dir / "personalized_clients"
    clients_dir.mkdir(parents=True, exist_ok=True)
    per_client: dict[str, dict[str, Any]] = {}
    for cid in sorted(manifest.clients):
        task_filter = _client_task_filter(
            list(manifest.clients[cid]["task_names"]), name_maps, requested
        )
        if not task_filter:
            logger.warning("%s: none of its tasks is in the evaluated suites", cid)
            continue
        # The client's newest state at or before the server round: a client that
        # sat out the last rounds keeps its older personal weights; a state from a
        # later round is never used.
        earlier = [
            (r, p) for r, p in client_checkpoints(states, cid) if r <= server_round
        ]
        if not earlier:
            raise FileNotFoundError(
                f"no client state for {cid} from round {server_round} or earlier under "
                f"{states}. Training keeps client states for its newest checkpoint "
                "only, unless fl.client_state_keep is null; evaluate that checkpoint. "
                "Each site writes client_states under its own fl.output_dir; with a "
                "relative fl.output_dir, copy every site's client_states folder into "
                "the run folder first."
            )
        client_round, client_ckpt = earlier[-1]
        if client_round < server_round:
            logger.warning(
                "%s: no client state from round %d; using its newest earlier one, "
                "from round %d",
                cid,
                server_round,
                client_round,
            )
        client_size, client_mtime_ns = _checkpoint_identity(client_ckpt)
        # Keyed on the checkpoints' identities (not only their paths), the eval
        # settings and the client's tasks, so a retrain into the same directory or
        # a changed split re-evaluates.
        provenance = {
            "server_checkpoint": str(server_ckpt),
            "server_checkpoint_size": server_size,
            "server_checkpoint_mtime_ns": server_mtime_ns,
            "client_checkpoint": str(client_ckpt),
            "client_checkpoint_size": client_size,
            "client_checkpoint_mtime_ns": client_mtime_ns,
            "seed": cfg.eval.seed,
            "n_episodes_per_task": cfg.eval.n_episodes_per_task,
            "n_action_steps": cfg.eval.n_action_steps,
            "eval_config_hash": eval_config_hash,
            "rollout_revision": libero.ROLLOUT_REVISION,
            "device": resolve_device(cfg.device).type,
            "task_filter": task_filter,
        }
        client_path = clients_dir / f"{cid}.json"
        if client_path.exists():
            cached = json.loads(client_path.read_text(encoding="utf-8"))
            if cached.pop("provenance", None) == provenance:
                logger.info("skipping %s: already evaluated", cid)
                per_client[cid] = cached
                continue
            logger.info("re-evaluating %s: provenance changed", cid)

        client_blob = torch.load(client_ckpt, map_location="cpu", weights_only=False)
        backend = backend_factory()
        assemble_personalized_state(backend, client_blob["weights"], server_shared)
        policy = backend.build_policy()
        apply_action_horizon(policy, cfg.eval.n_action_steps)
        bench_cfg = dataclasses.replace(
            cfg.eval.benchmark,
            extra={**(cfg.eval.benchmark.extra or {}), "task_filter": task_filter},
        )
        bench = LIBEROBenchmark.from_config(bench_cfg)
        result = bench.evaluate(
            policy,
            suites=sorted(task_filter),
            n_episodes_per_task=cfg.eval.n_episodes_per_task,
            seed=cfg.eval.seed,
        )
        suites_out = {
            s: {
                "n_episodes": r.n_episodes,
                "n_success": r.n_success,
                "success_rate": r.success_rate,
                "per_task": [dataclasses.asdict(t) for t in r.per_task],
            }
            for s, r in result.suites.items()
        }
        entry: dict[str, Any] = {
            "client_id": cid,
            "client_round": client_round,
            "task_names": list(manifest.clients[cid]["task_names"]),
            "n_episodes": sum(s["n_episodes"] for s in suites_out.values()),
            "n_success": sum(s["n_success"] for s in suites_out.values()),
            "suites": suites_out,
        }
        entry["success_rate"] = (
            entry["n_success"] / entry["n_episodes"] if entry["n_episodes"] else 0.0
        )
        tmp = client_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({**entry, "provenance": provenance}, indent=2), encoding="utf-8"
        )
        tmp.rename(client_path)
        per_client[cid] = entry
        del backend, policy, client_blob
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pooling no clients would report 0 of 0 episodes as a 0% success rate.
    if not per_client:
        raise ValueError(
            f"no client has a task in the evaluated suites {sorted(requested)}"
        )
    results = {
        "per_client": per_client,
        "personalized": pool_client_results(per_client),
        "server_checkpoint": str(server_ckpt),
        "seed": cfg.eval.seed,
        "n_episodes_per_task": cfg.eval.n_episodes_per_task,
    }
    results_path = eval_dir / "personalized_results.json"
    tmp = results_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    tmp.rename(results_path)
    logger.info(
        "personalized eval complete: %s (pooled %.3f over %d episodes)",
        results_path,
        results["personalized"]["success_rate"],
        results["personalized"]["n_episodes"],
    )
    return results_path
